"""Optional, read-only checks on the archived human assays. No model fitting."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from .report import check_folds
from .studies import CALM1, CYP2C9, TP53
from .supervised import align_table, read_table


def target_sensitivity(root=Path(".")):
    """Keep the three archived predictions fixed and compare Weile's two score conventions."""
    root = Path(root)
    folds = read_table(root / CALM1.folds)
    check_folds(folds)
    source = root / CALM1.folds.parent / "weile_2017_scores.csv"
    published = align_table(read_table(source), folds.mutant, str(source))
    y = folds.DMS_score.to_numpy()
    flipped = published.flipped_score.to_numpy()
    expected = y.copy()
    expected[y > 1] = 1 / y[y > 1]
    # ProteinGym rounds the published screen scores to nine decimal places.
    if (len(y) != 1813 or not np.isfinite(y).all()
            or not np.allclose(published.screen_score, y, atol=1e-9, rtol=0)
            or not np.allclose(flipped, expected, atol=1e-9, rtol=0)):
        raise ValueError("CALM1 scores disagree with the published Weile measurements")

    rows = []
    for model, folder, column in (
        ("ESM-2 150M", "esm2/150m", "esm2_score"),
        ("ESM-2 650M", "esm2/650m", "esm2_score"),
        ("ESM-C 600M", "esmc/600m", "esmc_score"),
    ):
        path = root / CALM1.zero_shot / folder / "predictions.csv"
        pred = align_table(read_table(path), folds.mutant, model)
        if (not pred.position.equals(folds.position)
                or not np.allclose(pred.DMS_score, y, atol=1e-12, rtol=0)
                or not np.isfinite(pred[column]).all()):
            raise ValueError(f"{model}: inconsistent CALM1 predictions")
        rows.append(dict(model=model, spearman_original=spearmanr(pred[column], y).statistic,
                         spearman_flipped=spearmanr(pred[column], flipped).statistic))
    return pd.DataFrame(rows).set_index("model"), int((y > 1).sum())


def same_site_agreement(root=Path("."), studies=None):
    """Compare two distinct observations per site across fixed archived readouts."""
    if studies is None:
        studies = (CALM1, *CYP2C9, *TP53)
    rows = []
    for study in studies:
        table = read_table(Path(root) / study.folds)
        check_folds(table)
        if not np.isfinite(table.DMS_score).all():
            raise ValueError(f"{study.label}: missing experimental scores")
        # Preserve the frozen CSV order within each position.
        table = table.sort_values("position", kind="stable")
        counts = table.groupby("position").size().to_numpy()
        starts = np.cumsum(counts) - counts
        eligible = counts >= 2
        starts, sizes = starts[eligible], counts[eligible]
        rng = np.random.default_rng(0)
        first = rng.integers(sizes, size=(2000, len(sizes)))
        second = rng.integers(sizes - 1, size=first.shape)
        second += second >= first  # Skip the first observation without changing the site.
        values = table.DMS_score.to_numpy()

        # Each row holds one draw across sites. Spearman uses average ranks for ties.
        def standard_ranks(indices):
            ranks = rankdata(values[starts + indices], axis=1)
            return (ranks - ranks.mean(axis=1, keepdims=True)) / ranks.std(axis=1, keepdims=True)

        rho = np.mean(standard_ranks(first) * standard_ranks(second), axis=1)
        if not np.isfinite(rho).all():
            raise ValueError(f"{study.label}: undefined same-site correlations")
        rows.append(dict(assay=study.label, sites_used=len(sizes), sites_total=len(counts),
                         mean_spearman=rho.mean()))
    return pd.DataFrame(rows).set_index("assay")


if __name__ == "__main__":
    scores, above_one = target_sensitivity()
    print(f"CALM1 · {above_one} punteggi sopra 1 su 1.813 varianti")
    print(scores.round(4).to_string())
    print("\nSomiglianza fra misure sperimentali dello stesso sito")
    print(same_site_agreement().round(4).to_string())
