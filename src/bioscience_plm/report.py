"""Audit archived readouts and compare metrics without fitting a model or loading a pLM."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import resolve_recorded_path, sha256
from .studies import STUDIES, TP53
from .supervised import (
    REPRESENTATIONS, ZERO_SHOT, align_table, load_results, metric_values,
    read_table, result_table, same_values,
)


def check_method(table, name, method):
    """Check pooled predictions, each held-out fold and the unweighted summaries."""
    regression = method["kind"] != "zero_shot"
    y, yhat = table["DMS_score"].to_numpy(), table[name].to_numpy()
    reports = method["folds"]
    if sorted(r["fold"] for r in reports) != list(range(5)):
        raise ValueError(f"{name}: require one report per fold")
    values = []
    for r in reports:
        mask = table["fold"].to_numpy() == r["fold"]
        if mask.sum() != r["n_test"]:
            raise ValueError(f"{name}: wrong fold size")
        measured = metric_values(y[mask], yhat[mask], regression)
        for key, value in measured.items():
            same_values([r["metrics"][key]], [value], f"{name} fold {r['fold']} {key}", 1e-12)
        values.append(measured)
    for key, value in metric_values(y, yhat, regression).items():
        v = [m[key] for m in values]
        summary = method["fold_summary"][key]
        same_values([method["oof_metrics"][key], summary["mean"], summary["std"]],
                    [value, np.mean(v), np.std(v, ddof=1)], f"{name} {key}", 1e-12)


def check_folds(frame):
    if (frame.empty or frame["mutant"].isna().any() or frame["mutant"].duplicated().any()
            or frame["position"].isna().any() or set(frame["fold"]) != set(range(5))):
        raise ValueError("Invalid variant identities, positions or fold labels")
    if not frame.groupby("position")["fold"].nunique().eq(1).all():
        raise ValueError("A position belongs to multiple test folds")


def read_study(study, root=Path(".")):
    """Combine the historical runs by mutant, keeping each identical control once."""
    root = Path(root)
    table = read_table(root / study.folds)
    check_folds(table)
    methods = {}
    for name in study.supervised_runs:
        directory = root / study.supervised / name
        pred, metrics = load_results(directory)
        if metrics["assay_id"] != study.assay_id:
            raise ValueError(f"{directory}: wrong assay")
        for recorded, digest in metrics["input_sha256"].items():
            if sha256(resolve_recorded_path(recorded, root)) != digest:
                raise ValueError(f"{directory}: changed input {recorded}")
        pred = align_table(pred, table["mutant"], str(directory))
        for col in ("position", "fold", "DMS_score"):
            same_values(pred[col], table[col].to_numpy(), col, 1e-12 if col == "DMS_score" else 0)
        for method, report in metrics["methods"].items():
            check_method(pred, method, report)
            if method in methods:
                same_values(pred[method], table[method].to_numpy(), f"duplicate {method}", 1e-12)
            else:
                methods[method] = report
                table[method] = pred[method].to_numpy()
    expected = {*ZERO_SHOT, *("ridge_" + key for key in REPRESENTATIONS)}
    if "krr_rbf" in study.supervised_runs:
        expected.update("krr_rbf_" + key for key in study.krr_representations)
    if not expected.issubset(methods):
        raise ValueError(f"{study.label}: missing {sorted(expected - methods.keys())}")
    return table, methods


def zero_shot_table(study, table, root=Path(".")):
    """Recalculate each archived correlation, including the same position folds."""
    root = Path(root)
    rows = {}
    esm2_all = json.loads((root / "configs" / "esm2-scale.json").read_text())
    known_sizes = {preset["name"] for preset in esm2_all}
    unknown = set(study.esm2_zero_shot_sizes) - known_sizes
    if unknown:
        raise ValueError(f"{study.label}: unknown ESM-2 zero-shot sizes {sorted(unknown)}")
    presets = [preset for preset in esm2_all if preset["name"] in study.esm2_zero_shot_sizes]
    if study.archived_esmc:
        presets.extend(json.loads((root / "configs" / "esmc-scale.json").read_text()))
    for preset in presets:
        size = preset["name"]
        family = "esmc" if "esmc-" in preset["model"] else "esm2"
        directory = root / study.zero_shot / family / size
        metrics = json.loads((directory / "metrics.json").read_text())
        run = json.loads((directory / "run.json").read_text())
        recorded_revision = run["model"].get("resolved_revision") or run["model"].get("requested_revision")
        if (metrics["assay_id"] != study.assay_id or metrics["scope"] != "full_assay"
                or metrics["n_variants"] != len(table) or run["status"] != "complete"
                or run["model"]["model_id"] != preset["model"]
                or recorded_revision != preset["revision"]):
            raise ValueError(f"{directory}: inconsistent model, assay or scope")
        df = read_table(directory / "predictions.csv")
        pred = align_table(df, table["mutant"], str(directory))
        for col in ("position", "DMS_score"):
            same_values(pred[col], table[col].to_numpy(), col, 1e-12)
        y = table["DMS_score"].to_numpy()
        scores = pred[f"{family}_score"].to_numpy()
        rho = metric_values(y, scores)["spearman"]
        same_values([rho], [metrics["spearman_rho"]], str(directory), 1e-12)
        if family == "esm2" and size == study.embedding_size:
            same_values(scores, table["zeroshot_masked"].to_numpy(), f"masked {size.upper()}", 1e-12)
            continue
        folds = [metric_values(y[idx], scores[idx])["spearman"]
                 for idx in table.groupby("fold").indices.values()]
        name = f"zeroshot_masked_{size}" if family == "esm2" else f"zeroshot_{family}_{size}"
        rows[name] = [0, np.mean(folds), np.std(folds, ddof=1), rho]
    return rows


def summary(root=Path("."), studies=STUDIES):
    """Return one row per assay and method. All scores are within-assay."""
    frames, shared = [], {}
    for study in studies:
        table, methods = read_study(study, root)
        split = table.set_index("mutant")[["position", "fold"]].sort_index()
        if not split.equals(shared.setdefault(study.features, split)):
            raise ValueError(f"{study.label}: conflicting split for shared features")
        frame = result_table({"methods": methods})
        for name, row in zero_shot_table(study, table, root).items():
            frame.loc[name, ["n_features", "spearman_fold_mean", "spearman_fold_std", "spearman_oof"]] = row
        frame["n_features"] = frame["n_features"].astype(int)
        emb = study.embedding_size
        frame = frame.rename(index={"zeroshot_masked": f"zeroshot_masked_{emb}",
                                    "zeroshot_wt": f"zeroshot_wt_{emb}"})
        frame.insert(0, "assay_id", study.assay_id)
        frame.insert(1, "assay", study.label)
        frame.insert(2, "n_variants", len(table))
        frame.insert(3, "n_positions", table.position.nunique())
        frames.append(frame.reset_index())
    return pd.concat(frames, ignore_index=True)


def spearman_table(frame):
    return frame.pivot(index="method", columns="assay", values="spearman_oof").reindex(
        index=frame.method.unique(), columns=frame.assay.unique())


def paired_comparisons(frame, studies=STUDIES, root=Path(".")):
    """Cross-check archived paired bootstrap intervals against recomputed scores for any studies."""
    root = Path(root)
    scores = frame.set_index(["assay_id", "method"])["spearman_oof"]
    rows = []
    for study in studies:
        aid = study.assay_id

        def append(method, baseline, rho, reference, delta, interval, replicates, seed):
            expected = [scores[aid, method], scores[aid, baseline], rho - reference]
            same_values([rho, reference, delta], expected, f"{aid}: {method}", 1e-12)
            low, high = interval
            if not (-2 <= low <= high <= 2 and (replicates, seed) == (2000, 0)):
                raise ValueError(f"{aid}: invalid paired bootstrap for {method}")
            rows.append(dict(assay_id=aid, assay=study.label, method=method, baseline=baseline,
                             spearman=rho, reference_spearman=reference, spearman_delta=delta,
                             low95=low, high95=high, replicates=replicates, seed=seed))

        if study.archived_esmc and study.esmc_comparison_baseline is not None:
            esmc = json.loads((root / study.zero_shot / "esmc/comparison.json").read_text())
            expected_n = int(frame.loc[frame.assay_id == aid, "n_variants"].iloc[0])
            if esmc["assay_id"] != aid or esmc["n_variants"] != expected_n or len(esmc.get("runs", [])) != 2:
                raise ValueError(f"{aid}: inconsistent ESM-C comparison")
            base, model = esmc["runs"]
            append("zeroshot_esmc_600m", f"zeroshot_masked_{study.esmc_comparison_baseline}",
                   model["spearman_rho"], base["spearman_rho"], model["delta_vs_first"],
                   model["delta_ci95"], esmc["bootstrap_replicates"], esmc["seed"])

        if "krr_rbf" in study.supervised_runs and study.krr_representations:
            krr = json.loads((root / study.supervised / "krr_rbf/metrics.json").read_text())
            paired = krr.get("baseline_comparison")
            if paired is None:
                raise ValueError(f"{aid}: missing baseline_comparison in KRR metrics")
            if (krr["assay_id"] != aid
                    or not set(study.krr_representations).issubset(paired["comparisons"])
                    or paired["baseline_predictions_sha256"] != sha256(root / study.supervised / "baseline/predictions.csv")):
                raise ValueError(f"{aid}: inconsistent comparison or Ridge baseline")
            for key in study.krr_representations:
                comp = paired["comparisons"][key]
                append("krr_rbf_" + key, "ridge_" + key, comp["model"]["spearman"],
                       comp["baseline"]["spearman"], comp["delta"]["spearman"],
                       comp["delta_ci95"]["spearman"], comp["replicates"], comp["seed"])
    return pd.DataFrame(rows)


def tp53_comparisons(frame, root=Path(".")):
    """Cross-check the archived paired intervals against the recomputed p53 scores."""
    return paired_comparisons(frame, studies=TP53, root=root)


def contrasts(study, root=Path(".")):
    """Paired, exploratory comparisons on fixed OOF predictions within one assay."""
    from .krr import paired_position_bootstrap

    table, methods = read_study(study, root)
    site = "ridge_emb_mut_pos"
    pair = site + "_delta"
    full = pair + "_mean_pooled"
    window = "ridge_mean_local_20"
    rows = []
    for left, right in ((pair, site), (window, site), (full, pair), (window, full)):
        out = paired_position_bootstrap(table.DMS_score, table.position, table[left], table[right],
                                        replicates=2000, seed=0)
        by_fold = {}
        for key in (left, right):
            by_fold[key] = {r["fold"]: r["metrics"]["spearman"] for r in methods[key]["folds"]}
        diffs = [by_fold[left][k] - by_fold[right][k] for k in range(5)]
        low, high = out["delta_ci95"]["spearman"]
        rows.append(dict(assay_id=study.assay_id, left=left, right=right,
                         spearman_delta=out["delta"]["spearman"], low95=low, high95=high,
                         folds_positive=sum(d > 0 for d in diffs), replicates=2000, seed=0,
                         **{f"delta_fold_{k}": value for k, value in enumerate(diffs)}))
    return rows


def run_report(args, parser):
    outputs = [
        p.resolve()
        for p in (args.output, args.contrasts, args.comparisons, args.tp53_comparisons)
        if p
    ]
    if len(set(outputs)) != len(outputs) or any(p.exists() for p in outputs):
        parser.error("Choose distinct new paths to preserve archived reports")
    frame = summary()
    all_comparisons = paired_comparisons(frame, studies=STUDIES)
    p53_comparisons = tp53_comparisons(frame)
    if args.output:
        frame.to_csv(args.output, index=False, mode="x", lineterminator="\n")
    if args.comparisons:
        all_comparisons.to_csv(args.comparisons, index=False, mode="x", lineterminator="\n")
    if args.tp53_comparisons:
        p53_comparisons.to_csv(args.tp53_comparisons, index=False, mode="x", lineterminator="\n")
    print(spearman_table(frame).round(4).to_string(na_rep="—"))
    if args.contrasts:
        rows = [row for study in STUDIES for row in contrasts(study)]
        pd.DataFrame(rows).to_csv(args.contrasts, index=False, mode="x", lineterminator="\n")


if __name__ == "__main__":
    from .cli import report_arguments

    parser = argparse.ArgumentParser(description=__doc__)
    report_arguments(parser)
    run_report(parser.parse_args(), parser)
