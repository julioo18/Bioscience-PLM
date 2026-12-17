"""Command line for ProteinGym experiments and archived reports."""

import argparse
import csv
import importlib.metadata
import json
import math
import os
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .data import ASSAY_ID, WINDOW_POLICIES, read_assay, read_reference, sha256, write_json
from .studies import DEFAULT_STUDY
from .download import prepare_data, verify_manifest


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Bioscience-PLM experiments and reports")
    commands = root.add_subparsers(dest="command", required=True)
    for name in ("download", "inspect", "run", "reuse-scores"):
        sub = commands.add_parser(name)
        sub.add_argument("--data-dir", type=Path, default=DEFAULT_STUDY.raw_dir)
        if name == "download":
            sub.add_argument("--archive", type=Path, help="Already downloaded official ZIP")
            sub.add_argument("--reference", type=Path, help="Already downloaded reference CSV")
            sub.add_argument("--assay-id", default=ASSAY_ID, help="ProteinGym DMS_id to prepare")
            sub.add_argument(
                "--derive-metadata",
                action="store_true",
                help="Derive DMS_substitutions.csv metadata from the extracted assay CSV",
            )
        if name in ("inspect", "run", "reuse-scores"):
            sub.add_argument("--assay-id", help="Expected ProteinGym DMS_id (defaults to manifest assay_id)")
        if name == "run":
            sub.add_argument("--output", type=Path, default=DEFAULT_STUDY.zero_shot / "esm2/run")
            sub.add_argument("--model", default="facebook/esm2_t12_35M_UR50D")
            sub.add_argument("--revision", help="HF commit; required when changing the default model")
            sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
            sub.add_argument("--batch-size", type=int, default=4)
            sub.add_argument("--threads", type=int, default=4, help="CPU intra-op threads")
            sub.add_argument("--warmup-batches", type=int, default=1)
            sub.add_argument("--limit-positions", type=int, help="Smoke test: first N observed positions; not a full benchmark")
            sub.add_argument("--window-policy", choices=WINDOW_POLICIES, default="forbid",
                             help="Context handling for references > 1022 residues (default: forbid)")
            sub.add_argument("--local-files-only", action="store_true", help="Use cached model/tokenizer without downloading")
        if name == "reuse-scores":
            sub.add_argument("--source", type=Path, required=True, help="Completed zero-shot run directory to reuse scores from")
            sub.add_argument("--output", type=Path, required=True, help="New output directory for reused scores")
    reports = commands.add_parser("report", help="Audit archived results and display within-assay metrics")
    report_arguments(reports)
    return root


def report_arguments(parser):
    parser.add_argument("--output", type=Path, help="Optional new summary CSV")
    parser.add_argument("--contrasts", type=Path, help="Optional new CSV with paired OOF comparisons")
    parser.add_argument("--comparisons", type=Path, help="Export paired model comparisons across all archived studies")
    parser.add_argument("--tp53-comparisons", type=Path, help="Export the paired p53 model comparisons")


def run(args, metadata, rows, variants, summary, manifest):
    if args.batch_size < 1 or args.threads < 1 or args.warmup_batches < 0:
        raise ValueError("Batch size/threads must be positive; warmup must be nonnegative")
    if args.limit_positions is not None and args.limit_positions < 1:
        raise ValueError("--limit-positions must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty; select a new --output to preserve previous runs")
    from .scoring import MODEL_ID, MODEL_REVISION, load_model, score_variants, select_device
    from .evaluation import evaluate, plot_results
    import torch

    revision = args.revision
    if revision is None:
        if args.model != MODEL_ID:
            raise ValueError("Supply --revision with the commit for your chosen model")
        revision = MODEL_REVISION
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    device = select_device(args.device)
    full_count = len(rows)
    if args.limit_positions is not None:
        selected = set(sorted({v.position for v in variants})[:args.limit_positions])
        pairs = [(r, v) for r, v in zip(rows, variants) if v.position in selected]
        rows, variants = map(list, zip(*pairs))
    smoke = args.limit_positions is not None
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "inspection.json", summary)
    write_json(args.output / "input_manifest.json", manifest)
    write_json(args.output / "assay_metadata.json", metadata)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["revision"] = revision
    write_json(args.output / "config.json", config)
    start = time.perf_counter()
    assay_id = metadata["DMS_id"]
    try:
        model, tokenizer, model_info = load_model(args.model, revision, device, args.local_files_only)
        predictions, performance = score_variants(
            model, tokenizer, metadata["target_seq"], variants, args.batch_size, args.warmup_batches,
            window_policy=args.window_policy,
        )
        score_column = "esmc_score" if model_info.get("family") == "esmc" else "esm2_score"
        observed = [r["DMS_score"] for r in rows]
        metrics = evaluate(observed, predictions)
        metrics.update({"assay_id": assay_id, "scope": "smoke_test" if smoke else "full_assay", "full_assay_n": full_count, "score_column": score_column})
        with (args.output / "predictions.csv").open("w", newline="") as handle:
            fields = ["mutant", "position", "wild_type", "alternate", "DMS_score", score_column]
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            for row, variant, score in zip(rows, variants, predictions):
                writer.writerow({"mutant": row["mutant"], "position": variant.position,
                                 "wild_type": variant.wild_type, "alternate": variant.alternate,
                                 "DMS_score": row["DMS_score"], score_column: score})
        plot_results(observed, predictions, [v.position for v in variants], args.output,
                     assay_id + (" — SMOKE TEST ONLY" if smoke else ""),
                     score_label="ESM-C masked log ratio" if score_column == "esmc_score" else "ESM-2 masked log ratio")
        source_files = sorted(Path(__file__).parent.glob("*.py"))
        environment = {
            "python": sys.version, "platform": platform.platform(), "cpu": platform.processor(),
            "logical_cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "torch_cuda_version": torch.version.cuda, "seed": 0, "tf32": False,
            "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy", "scipy", "matplotlib")},
            "source_sha256": {p.name: sha256(p) for p in source_files},
        }
        if model_info.get("family") == "esmc":
            environment["packages"]["esm"] = importlib.metadata.version("esm")
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
        if freeze.returncode == 0:
            (args.output / "environment.txt").write_text(freeze.stdout)
        else:
            # uv-created environments need not include pip.
            packages = sorted({f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()})
            (args.output / "environment.txt").write_text("\n".join(packages) + "\n")
        write_json(args.output / "metrics.json", metrics)
        write_json(args.output / "run.json", {
            "status": "complete", "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": model_info, "performance": performance, "environment": environment,
            "run_seconds_including_load_and_outputs": time.perf_counter() - start,
        })
        print(json.dumps(metrics, indent=2))
        print(f"Results saved to {args.output}")
    except Exception as error:
        write_json(args.output / "failure.json", {"status": "failed", "error": str(error)})
        raise


def reuse_scores(args, metadata, rows, variants, summary, manifest):
    """Reuse completed zero-shot scores across assays that share an identical WT sequence."""
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError("Output directory is not empty; select a new --output to preserve previous runs")
    from .evaluation import evaluate, plot_results

    for required_file in ("run.json", "metrics.json", "assay_metadata.json", "predictions.csv"):
        if not (args.source / required_file).is_file():
            raise ValueError(f"Source run lacks required file: {args.source / required_file}")

    source_run = json.loads((args.source / "run.json").read_text())
    source_metrics = json.loads((args.source / "metrics.json").read_text())
    source_metadata = json.loads((args.source / "assay_metadata.json").read_text())
    if source_run.get("status") != "complete" or source_metrics.get("scope") != "full_assay":
        raise ValueError("Can only reuse scores from a completed full_assay run")
    if source_metadata.get("target_seq") != metadata["target_seq"]:
        raise ValueError(
            "Cannot reuse scores: source target_seq differs from target assay "
            f"({source_metadata.get('DMS_id')} vs {metadata['DMS_id']})"
        )
    score_column = source_metrics.get("score_column", "esm2_score")
    if score_column not in ("esm2_score", "esmc_score"):
        raise ValueError(f"Unsupported score column in source run: {score_column!r}")

    with (args.source / "predictions.csv").open(newline="") as handle:
        reader = csv.DictReader(handle)
        src_fields = set(reader.fieldnames or [])
        required_cols = {"mutant", "position", "wild_type", "alternate", score_column}
        if not required_cols.issubset(src_fields):
            raise ValueError(f"Source predictions.csv missing columns: {sorted(required_cols - src_fields)}")
        lookup = {}
        for src_row in reader:
            mutant = src_row["mutant"]
            if mutant in lookup:
                raise ValueError(f"Duplicate mutant in source predictions.csv: {mutant}")
            lookup[mutant] = src_row

    predictions = []
    for row, variant in zip(rows, variants):
        mutant = row["mutant"]
        if mutant not in lookup:
            raise ValueError(f"Target variant {mutant} is missing from source predictions")
        src_row = lookup[mutant]
        if (int(src_row["position"]), src_row["wild_type"], src_row["alternate"]) != (
            variant.position,
            variant.wild_type,
            variant.alternate,
        ):
            raise ValueError(f"Annotation mismatch for {mutant} in source predictions")
        score = float(src_row[score_column])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite reused score for {mutant}")
        predictions.append(score)

    assay_id = metadata["DMS_id"]
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "inspection.json", summary)
    write_json(args.output / "input_manifest.json", manifest)
    write_json(args.output / "assay_metadata.json", metadata)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config["assay_id"] = assay_id
    write_json(args.output / "config.json", config)
    start = time.perf_counter()
    try:
        observed = [r["DMS_score"] for r in rows]
        metrics = evaluate(observed, predictions)
        metrics.update({
            "assay_id": assay_id,
            "scope": "full_assay",
            "full_assay_n": len(rows),
            "score_column": score_column,
        })
        with (args.output / "predictions.csv").open("w", newline="") as handle:
            fields = ["mutant", "position", "wild_type", "alternate", "DMS_score", score_column]
            writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            for row, variant, score in zip(rows, variants, predictions):
                writer.writerow({
                    "mutant": row["mutant"],
                    "position": variant.position,
                    "wild_type": variant.wild_type,
                    "alternate": variant.alternate,
                    "DMS_score": row["DMS_score"],
                    score_column: score,
                })
        plot_results(
            observed,
            predictions,
            [v.position for v in variants],
            args.output,
            assay_id,
            score_label="ESM-C masked log ratio" if score_column == "esmc_score" else "ESM-2 masked log ratio",
        )
        write_json(args.output / "metrics.json", metrics)
        write_json(args.output / "run.json", {
            "status": "complete",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": source_run["model"],
            "performance": source_run["performance"],
            "reused_from": {
                "source_dir": str(args.source),
                "source_assay_id": source_metrics["assay_id"],
                "source_predictions_sha256": sha256(args.source / "predictions.csv"),
            },
            "run_seconds": time.perf_counter() - start,
        })
        print(json.dumps(metrics, indent=2))
        print(f"Results saved to {args.output}")
    except Exception as error:
        write_json(args.output / "failure.json", {"status": "failed", "error": str(error)})
        raise


def main():
    root = parser()
    args = root.parse_args()
    try:
        if args.command == "report":
            from .report import run_report
            return run_report(args, root)
        if args.command == "download":
            manifest = prepare_data(
                args.data_dir,
                args.archive,
                args.reference,
                assay_id=args.assay_id,
                derive_metadata=args.derive_metadata,
            )
            print(json.dumps(manifest, indent=2))
            return
        manifest = verify_manifest(args.data_dir)
        assay_id = args.assay_id or manifest["assay_id"]
        if args.assay_id is not None and args.assay_id != manifest["assay_id"]:
            raise ValueError(
                f"Requested --assay-id {args.assay_id!r} differs from manifest assay_id {manifest['assay_id']!r}"
            )
        metadata = read_reference(args.data_dir / "DMS_substitutions.csv", assay_id=assay_id)
        rows, variants, summary = read_assay(args.data_dir / f"{assay_id}.csv", metadata)
        if args.command == "inspect":
            print(json.dumps({"metadata": metadata, "inspection": summary}, indent=2))
        elif args.command == "reuse-scores":
            reuse_scores(args, metadata, rows, variants, summary, manifest)
        else:
            run(args, metadata, rows, variants, summary, manifest)
    except (OSError, ValueError, ImportError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    main()
