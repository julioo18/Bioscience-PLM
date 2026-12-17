"""Regional analysis of the frozen Giacomelli p53 Ridge predictions, on CPU."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .report import read_study
from .studies import TP53


# Inclusive, one-based residue numbers. Preserve the original notebook definition.
PRIMARY_DBD = (95, 292)
ALTERNATIVE_DBD = (102, 292)
GIACOMELLI = tuple(s for s in TP53 if s.assay_id.startswith("P53_HUMAN_Giacomelli_2018_"))
SCORES = ["DMS_score", "ridge_emb_mut_pos", "ridge_mean_local_20"]
REPLICATES = 2000
SEED = 0


def _region(blocks, rng, replicates):
    """Keep the 19 substitutions and both predictions together at each sampled site."""
    n = len(blocks)
    site, window = spearmanr(blocks.reshape(-1, 3)).statistic[0, 1:]
    draws = rng.integers(n, size=(replicates, n))
    deltas = np.empty(replicates)
    for start in range(0, replicates, 50):
        batch = draws[start:start + 50]
        sample = blocks[batch].reshape(len(batch), -1, 3)
        # Rerank after resampling. Repeated sites create ties even for unique inputs.
        ranks = rankdata(sample, axis=1, method="average")
        ranks -= ranks.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(ranks, axis=1, keepdims=True)
        if not np.all(norms > 0):
            raise ValueError("Undefined regional Spearman correlation")
        ranks /= norms
        # The dot product of centered unit ranks is Spearman's rho.
        deltas[start:start + len(batch)] = (
            ranks[:, :, 0] * (ranks[:, :, 2] - ranks[:, :, 1])
        ).sum(axis=1)
    low, high = np.quantile(deltas, [0.025, 0.975])
    return dict(n_sites=n, n_variants=n * 19, rho_site=site, rho_window20=window,
                delta=window - site, low95=low, high95=high), deltas


def _giacomelli_blocks(table):
    ordered = table.sort_values(["position", "mutant"])
    if not np.array_equal(ordered.position.to_numpy(), np.repeat(np.arange(1, 394), 19)):
        raise ValueError("Expected 19 substitutions at each of the 393 Giacomelli sites")
    values = ordered[SCORES].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite Giacomelli score")
    return values.reshape(393, 19, 3)


def regional_analysis(root=Path("."), *, replicates=REPLICATES, seed=SEED):
    """Compare window minus site within each region, then outside minus inside."""
    if replicates < 1:
        raise ValueError("Require positive bootstrap count")
    rows = []
    shared_split = None
    for study in GIACOMELLI:
        table, _ = read_study(replace(study, supervised_runs=("baseline",)), root)
        split = table.set_index("mutant")[["position", "fold"]].sort_index()
        if shared_split is not None and not split.equals(shared_split):
            raise ValueError("Giacomelli variant, position or fold mismatch")
        shared_split = split
        blocks = _giacomelli_blocks(table)
        for start, end in (PRIMARY_DBD, ALTERNATIVE_DBD):
            rng = np.random.default_rng(seed)
            # Independent draws in the two strata, identical site draws across assays.
            inside, boot_in = _region(blocks[start - 1:end], rng, replicates)
            other = np.concatenate((blocks[:start - 1], blocks[end:]))
            outside, boot_out = _region(other, rng, replicates)
            low, high = np.quantile(boot_out - boot_in, [0.025, 0.975])
            rows.append(dict(
                assay_id=study.assay_id, assay=study.label, dbd_start=start, dbd_end=end,
                **{"inside_" + key: value for key, value in inside.items()},
                **{"outside_" + key: value for key, value in outside.items()},
                outside_minus_inside=outside["delta"] - inside["delta"],
                contrast_low95=low, contrast_high95=high, replicates=replicates, seed=seed,
            ))
    return pd.DataFrame(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="Optional new CSV for the six comparisons")
    args = parser.parse_args(argv)
    if args.output and args.output.exists():
        parser.error("Choose a new path to preserve archived results")
    frame = regional_analysis()
    if args.output:
        frame.to_csv(args.output, index=False, mode="x", lineterminator="\n")
    columns = ["assay", "dbd_start", "dbd_end", "inside_delta", "outside_delta",
               "outside_minus_inside", "contrast_low95", "contrast_high95"]
    print(frame[columns].round(5).to_string(index=False))


if __name__ == "__main__":
    main()
