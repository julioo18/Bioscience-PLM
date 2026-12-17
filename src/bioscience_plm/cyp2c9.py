"""Re-rank archived CYP2C9 predictions on the same published observations."""
from pathlib import Path

import pandas as pd

from .report import read_study, zero_shot_table
from .studies import CYP2C9
from .supervised import align_table, read_table


def matched_summary(root=Path(".")):
    """Return descriptive Spearman correlations on the Amorosi assay intersection."""
    root = Path(root)
    tables = []
    for study in CYP2C9:
        table, methods = read_study(study, root)
        zero_shot_table(study, table, root)
        frame = table[["mutant", "position", "fold", "DMS_score", *methods]].rename(
            columns={"zeroshot_wt": "zeroshot_wt_150m", "zeroshot_masked": "zeroshot_masked_150m"}
        )
        for folder, score, method in (
            ("esm2/650m", "esm2_score", "zeroshot_masked_650m"),
            ("esmc/600m", "esmc_score", "zeroshot_esmc_600m"),
        ):
            predictions = read_table(root / study.zero_shot / folder / "predictions.csv")
            frame[method] = align_table(predictions, frame.mutant, folder)[score].to_numpy()
        tables.append(frame.set_index("mutant"))

    activity, abundance = tables
    sites = pd.concat([t[["position", "fold"]] for t in tables])
    if sites.groupby("position").fold.nunique().ne(1).any():
        raise ValueError("CYP2C9 has inconsistent position folds across assays")
    shared = activity.index.intersection(abundance.index)
    a, b = activity.loc[shared], abundance.loc[shared]
    if (len(shared), a.position.nunique()) != (4421, 464) or not a.position.equals(b.position):
        raise ValueError("Unexpected overlap between the published CYP2C9 assays")
    methods = a.columns.drop(["position", "fold", "DMS_score"])
    if set(a.columns) != set(b.columns) or a.isna().any().any() or b.isna().any().any():
        raise ValueError("Incomplete paired CYP2C9 observations")
    scores = pd.DataFrame({
        "activity": a[methods].corrwith(a.DMS_score, method="spearman"),
        "abundance": b[methods].corrwith(b.DMS_score, method="spearman"),
    })
    scores.index.name = "method"
    return scores, a.DMS_score.corr(b.DMS_score, method="spearman")
