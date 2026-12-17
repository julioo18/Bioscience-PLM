"""Check the two aggregate views without loading predictions or model weights."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from bioscience_plm.heatmaps import METHODS, RIDGE, comparison_tables, heatmaps
from bioscience_plm.studies import ALL_REPRESENTATIONS
from bioscience_plm.supervised import read_table

SUMMARY = Path(__file__).resolve().parents[1] / "results/summary.csv"


class HeatmapTests(unittest.TestCase):
    def test_cells_match_pooled_scores_in_csv_order(self):
        frame = read_table(SUMMARY)
        expected = frame.set_index(["assay", "method"]).spearman_oof
        self.assertEqual(list(RIDGE), ["ridge_" + key for key in ALL_REPRESENTATIONS])
        self.assertEqual(list(METHODS), [
            "zeroshot_masked_150m", "zeroshot_masked_650m", "zeroshot_esmc_600m",
            "ridge_emb_mut_pos_delta", "krr_rbf_emb_mut_pos_delta",
        ])
        for table, methods in zip(comparison_tables(SUMMARY), (RIDGE, METHODS)):
            self.assertEqual(list(table.columns), list(frame.assay.unique()))
            self.assertEqual(list(table.index), list(methods.values()))
            for method, row in methods.items():
                for assay in table.columns:
                    if (assay, method) in expected.index:
                        self.assertEqual(table.at[row, assay], expected[assay, method])
                    else:
                        self.assertTrue(pd.isna(table.at[row, assay]))

    def test_new_assay_missing_method_and_negative_score(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "summary.csv"
            frame = read_table(SUMMARY)
            extra = frame.loc[frame.method == "ridge_emb_mut_pos_delta"].head(1).assign(
                assay="New assay", assay_id="test", spearman_oof=-0.2)
            pd.concat([frame, extra]).to_csv(path, index=False)
            ridge, methods = comparison_tables(path)
            self.assertEqual(ridge.columns[-1], "New assay")
            self.assertEqual(methods.at["Ridge · sito + delta", "New assay"], -0.2)
            self.assertTrue(pd.isna(methods.at["ESM-2 650M", "New assay"]))
            figures = heatmaps(path)
            self.assertEqual(set(figures), {"ridge_all_assays.png", "methods_all_assays.png"})
            self.assertTrue(all(data.startswith(b"\x89PNG") for data in figures.values()))
            self.assertEqual(list(Path(work).iterdir()), [path])

    def test_duplicate_and_invalid_values_are_rejected(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work) / "summary.csv"
            frame = read_table(SUMMARY)
            pd.concat([frame, frame.head(1)]).to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                comparison_tables(path)
            for value in (1.01, float("nan")):
                frame.loc[0, "spearman_oof"] = value
                frame.to_csv(path, index=False)
                with self.assertRaisesRegex(ValueError, "spearman_oof"):
                    comparison_tables(path)
