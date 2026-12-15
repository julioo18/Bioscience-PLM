"""Determinism, balance, and reuse checks for the position-fold generator."""

import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import pandas as pd

from bioscience_plm.data import read_reference
from bioscience_plm.download import prepare_data
from bioscience_plm.folds import assign_position_folds, build_folds_table, load_position_fold_map, main as folds_main


class FoldsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.reference = "ACDEFGHIKLMN"
        self.assay_id = "SYNTH_FOLDS_2025"
        self.rows = [
            {
                "mutant": f"{aa}{p + 1}{alt}",
                "mutated_sequence": self.reference[:p] + alt + self.reference[p + 1 :],
                "DMS_score": str(float(p) + j * 0.25),
            }
            for p, aa in enumerate(self.reference)
            for j, alt in enumerate("WY")
        ]

    def _prepare_assay(self, assay_id: str, rows: list[dict]) -> Path:
        csv_path = self.root / f"{assay_id}.csv"
        with csv_path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["mutant", "mutated_sequence", "DMS_score"])
            writer.writeheader()
            writer.writerows(rows)
        zip_path = self.root / f"{assay_id}.zip"
        with zipfile.ZipFile(zip_path, "w") as archive:
            archive.write(csv_path, f"DMS_ProteinGym_substitutions/{assay_id}.csv")
        data_dir = self.root / f"data_{assay_id}"
        prepare_data(data_dir, archive=zip_path, assay_id=assay_id, derive_metadata=True)
        return data_dir

    def test_assign_position_folds_deterministic_and_balanced(self):
        positions = list(range(1, 24))
        first = assign_position_folds(positions, n_folds=5, seed=0)
        second = assign_position_folds(positions, n_folds=5, seed=0)
        self.assertEqual(first, second)
        self.assertEqual(set(first.keys()), set(positions))
        counts = [sum(1 for f in first.values() if f == k) for k in range(5)]
        self.assertLessEqual(max(counts) - min(counts), 1)

    def test_build_folds_table_columns_order_and_invariants(self):
        data_dir = self._prepare_assay(self.assay_id, self.rows)
        meta = read_reference(data_dir / "DMS_substitutions.csv", assay_id=self.assay_id)
        df, info = build_folds_table(data_dir / f"{self.assay_id}.csv", meta, n_folds=5, seed=0)
        self.assertEqual(list(df.columns), ["mutant", "wt_aa", "position", "mut_aa", "DMS_score", "fold"])
        self.assertEqual(df["mutant"].tolist(), [r["mutant"] for r in self.rows])
        self.assertEqual(info["n_variants"], len(self.rows))
        self.assertEqual(info["n_positions"], len(self.reference))
        self.assertTrue(df.groupby("position")["fold"].nunique().eq(1).all())

    def test_position_map_reuse_and_missing_position_rejection(self):
        data_a = self._prepare_assay("SYNTH_A", self.rows)
        folds_a = self.root / "folds_a.csv"
        self.assertEqual(folds_main(["--data-dir", str(data_a), "--output", str(folds_a), "--seed", "0"]), 0)
        self.assertTrue(folds_a.with_suffix(".csv.meta.json").is_file())

        rows_b = [
            {**r, "DMS_score": str(float(r["DMS_score"]) * -1.0)}
            for r in self.rows
        ]
        data_b = self._prepare_assay("SYNTH_B", rows_b)
        folds_b = self.root / "folds_b.csv"
        self.assertEqual(
            folds_main([
                "--data-dir", str(data_b),
                "--output", str(folds_b),
                "--position-map-from", str(folds_a),
            ]),
            0,
        )
        map_a = load_position_fold_map(folds_a)
        map_b = load_position_fold_map(folds_b)
        self.assertEqual(map_a, map_b)
        meta_b = json.loads(folds_b.with_suffix(".csv.meta.json").read_text())
        self.assertEqual(meta_b["position_map_from"], str(folds_a))

        partial_folds = pd.read_csv(folds_a)
        partial_path = self.root / "partial_folds.csv"
        partial_folds[partial_folds["position"] != 1].to_csv(partial_path, index=False)
        with self.assertRaises(SystemExit):
            folds_main([
                "--data-dir", str(data_b),
                "--output", str(self.root / "folds_fail.csv"),
                "--position-map-from", str(partial_path),
            ])


if __name__ == "__main__":
    unittest.main()
