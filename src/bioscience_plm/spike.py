"""Re-rank archived Spike RBD predictions on the same published observations."""
from pathlib import Path

import pandas as pd

from .report import read_study, zero_shot_table
from .studies import SARS2_SPIKE
from .supervised import align_table, read_table


def matched_summary(root=Path(".")):
    """Return descriptive Spearman correlations on the Starr 2020 assay intersection."""
    root = Path(root)
    tables = []
    for study in SARS2_SPIKE:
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

    binding, expression = tables
    sites = pd.concat([t[["position", "fold"]] for t in tables])
    if sites.groupby("position").fold.nunique().ne(1).any():
        raise ValueError("Spike RBD has inconsistent position folds across assays")
    shared = binding.index.intersection(expression.index)
    a, b = binding.loc[shared], expression.loc[shared]
    if (len(shared), a.position.nunique()) != (3797, 201) or not a.position.equals(b.position):
        raise ValueError("Unexpected overlap between the published Spike RBD assays")
    methods = a.columns.drop(["position", "fold", "DMS_score"])
    if set(a.columns) != set(b.columns) or a.isna().any().any() or b.isna().any().any():
        raise ValueError("Incomplete paired Spike RBD observations")
    scores = pd.DataFrame({
        "binding": a[methods].corrwith(a.DMS_score, method="spearman"),
        "expression": b[methods].corrwith(b.DMS_score, method="spearman"),
    })
    scores.index.name = "method"
    return scores, a.DMS_score.corr(b.DMS_score, method="spearman")


if __name__ == "__main__":
    scores, agreement = matched_summary()
    print(f"Spike RBD · 3.797 varianti comuni (201 siti) · Spearman binding–expression = {agreement:.4f}")
    print(scores.round(4).to_string())
