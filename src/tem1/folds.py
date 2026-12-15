"""Generate deterministic position-wise cross-validation fold tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import read_assay, read_reference, sha256, write_json
from .download import verify_manifest


def assign_position_folds(positions: list[int], n_folds: int = 5, seed: int = 0) -> dict[int, int]:
    """Shuffle unique positions deterministically and assign them round-robin to folds."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    unique = sorted({int(p) for p in positions})
    if len(unique) < n_folds:
        raise ValueError(f"Need at least {n_folds} unique positions; got {len(unique)}")
    rng = np.random.default_rng(seed)
    perm = rng.permutation(unique)
    return {int(pos): int(i % n_folds) for i, pos in enumerate(perm)}


def load_position_fold_map(path: Path, n_folds: int = 5) -> dict[int, int]:
    """Load and validate an existing position -> fold mapping from a folds CSV."""
    if n_folds < 2:
        raise ValueError("n_folds must be at least 2")
    frame = pd.read_csv(path)
    required = {"position", "fold"}
    if frame.empty or not required.issubset(frame.columns):
        raise ValueError(f"{path}: require non-empty table with columns {sorted(required)}")
    for column in ("position", "fold"):
        values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
            raise ValueError(f"{path}: {column} must contain finite integers")
        frame[column] = values.astype(np.int64)
    if set(frame["fold"]) != set(range(n_folds)):
        raise ValueError(f"{path}: expected fold labels 0..{n_folds - 1}")
    if not frame.groupby("position")["fold"].nunique().eq(1).all():
        raise ValueError(f"{path}: a position belongs to more than one fold")
    dedup = frame[["position", "fold"]].drop_duplicates()
    return {int(row.position): int(row.fold) for row in dedup.itertuples()}


def build_folds_table(
    assay_path: Path,
    metadata: dict,
    n_folds: int = 5,
    seed: int = 0,
    position_folds: dict[int, int] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Construct a folds DataFrame matching stiffler_single_folds.csv in assay row order."""
    rows, variants, _ = read_assay(assay_path, metadata)
    obs_pos = sorted({v.position for v in variants})
    if position_folds is not None:
        missing = sorted(set(obs_pos) - set(position_folds))
        if missing:
            raise ValueError(f"Position fold map lacks {len(missing)} observed positions, e.g. {missing[:5]}")
        pos_map = {p: int(position_folds[p]) for p in obs_pos}
    else:
        pos_map = assign_position_folds(obs_pos, n_folds=n_folds, seed=seed)

    records = [
        {
            "mutant": row["mutant"],
            "wt_aa": variant.wild_type,
            "position": int(variant.position),
            "mut_aa": variant.alternate,
            "DMS_score": float(row["DMS_score"]),
            "fold": int(pos_map[variant.position]),
        }
        for row, variant in zip(rows, variants)
    ]
    df = pd.DataFrame(records, columns=["mutant", "wt_aa", "position", "mut_aa", "DMS_score", "fold"])
    if set(df["fold"]) != set(range(n_folds)):
        raise ValueError(f"Expected all {n_folds} folds to be populated")
    if not df.groupby("position")["fold"].nunique().eq(1).all():
        raise ValueError("A position belongs to more than one fold")

    fold_counts = [
        {
            "fold": int(k),
            "n_variants": int(len(group)),
            "n_positions": int(group["position"].nunique()),
        }
        for k, group in df.groupby("fold")
    ]
    info = {
        "assay_id": metadata["DMS_id"],
        "n_folds": int(n_folds),
        "seed": None if position_folds is not None else int(seed),
        "n_variants": int(len(df)),
        "n_positions": int(df["position"].nunique()),
        "fold_counts": fold_counts,
    }
    return df, info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared assay directory with manifest.json")
    parser.add_argument("--assay-id", help="Expected ProteinGym DMS_id (defaults to manifest assay_id)")
    parser.add_argument("--output", type=Path, required=True, help="Output CSV path for folds table")
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--position-map-from", type=Path, help="Optional existing folds CSV to reuse position->fold map")
    args = parser.parse_args(argv)

    if args.output.exists():
        raise SystemExit(f"Error: output already exists: {args.output}")

    try:
        manifest = verify_manifest(args.data_dir)
        assay_id = args.assay_id or manifest["assay_id"]
        if args.assay_id is not None and args.assay_id != manifest["assay_id"]:
            raise ValueError(
                f"Requested --assay-id {args.assay_id!r} differs from manifest assay_id {manifest['assay_id']!r}"
            )
        metadata = read_reference(args.data_dir / "DMS_substitutions.csv", assay_id=assay_id)
        assay_path = args.data_dir / f"{assay_id}.csv"
        position_folds = (
            load_position_fold_map(args.position_map_from, n_folds=args.n_folds)
            if args.position_map_from is not None
            else None
        )
        df, info = build_folds_table(
            assay_path,
            metadata,
            n_folds=args.n_folds,
            seed=args.seed,
            position_folds=position_folds,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.output, index=False, lineterminator="\n")
        meta_path = args.output.with_suffix(args.output.suffix + ".meta.json")
        meta = {
            **info,
            "folds_sha256": sha256(args.output),
            "assay_sha256": sha256(assay_path),
            "position_map_from": str(args.position_map_from) if args.position_map_from is not None else None,
            "position_map_from_sha256": sha256(args.position_map_from) if args.position_map_from is not None else None,
        }
        write_json(meta_path, meta)
        print(json.dumps(meta, indent=2))
        return 0
    except (OSError, ValueError) as error:
        raise SystemExit(f"Error: {error}") from error


if __name__ == "__main__":
    raise SystemExit(main())
