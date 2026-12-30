"""Integrity of the archived conserved-protein experiments (E. coli DHFR, Yeast Ubiquitin)."""
import csv
import json
import unittest
import zipfile
from pathlib import Path

import numpy as np

from bioscience_plm.calm1 import same_site_agreement
from bioscience_plm.data import sha256
from bioscience_plm.folds import assign_position_folds
from bioscience_plm.krr import KRR_ALPHA_GRID, KRR_GAMMA_MULTIPLIERS
from bioscience_plm.report import check_folds, paired_comparisons, summary
from bioscience_plm.studies import ARCHIVE, DYR_ECOLI, RL40A_YEAST, STUDIES
from bioscience_plm.supervised import read_table

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_DHFR = ROOT / "data/processed/dyr_ecoli/reference.csv"
REFERENCE_UBIQUITIN = ROOT / "data/processed/ubiquitin/reference.csv"
CONSERVED_STUDIES = (DYR_ECOLI, RL40A_YEAST)


class ConservedBenchmarkTests(unittest.TestCase):
    def test_published_targets_reference_and_fixed_folds(self):
        ref_groups = (
            (REFERENCE_DHFR, (DYR_ECOLI,)),
            (REFERENCE_UBIQUITIN, (RL40A_YEAST,)),
        )

        with zipfile.ZipFile(ROOT / ARCHIVE) as archive:
            for ref_path, group in ref_groups:
                with ref_path.open(newline="", encoding="utf-8-sig") as handle:
                    ref_rows = {row["DMS_id"]: row for row in csv.DictReader(handle)}
                self.assertEqual(set(ref_rows), {s.assay_id for s in group})
                reference = read_table(ref_path).set_index("DMS_id")
                self.assertTrue(reference.index.is_unique)
                for study in group:
                    with self.subTest(assay=study.assay_id), archive.open(study.member) as handle:
                        original = read_table(handle).set_index("mutant")
                        self.assertTrue(original.index.is_unique)
                        folds = read_table(ROOT / study.folds)
                        check_folds(folds)
                        metadata = json.loads((ROOT / study.folds.with_suffix(".csv.meta.json")).read_text())
                        self.assertEqual(metadata["folds_sha256"], sha256(ROOT / study.folds))
                        manifest_path = ROOT / study.zero_shot / "esm2/150m/input_manifest.json"
                        checksums = json.loads(manifest_path.read_text())["sha256"]
                        self.assertEqual(checksums[f"{study.assay_id}.csv"], metadata["assay_sha256"])
                        assay_meta = json.loads(
                            (ROOT / study.zero_shot / "esm2/150m/assay_metadata.json").read_text(encoding="utf-8")
                        )
                        self.assertEqual(assay_meta, ref_rows[study.assay_id])
                        self.assertEqual(len(folds), reference.loc[study.assay_id, "DMS_number_single_mutants"])
                        self.assertEqual(set(folds.mutant), set(original.index))
                        np.testing.assert_allclose(
                            folds.DMS_score, original.loc[folds.mutant, "DMS_score"], rtol=0, atol=1e-12
                        )
                        expected = assign_position_folds(folds.position.tolist(), seed=0)
                        np.testing.assert_array_equal(folds.fold, folds.position.map(expected))

    def test_conserved_sequence_window_and_precision_metadata(self):
        expected_by_study = {
            DYR_ECOLI: {
                "policy": "forbid", "windowed": False, "start": 1, "end": 159, "length": 159, "full_length": 159
            },
            RL40A_YEAST: {
                "policy": "forbid", "windowed": False, "start": 1, "end": 128, "length": 128, "full_length": 128
            },
        }
        for study, expected in expected_by_study.items():
            with self.subTest(assay=study.assay_id):
                for folder in ("esm2/150m", "esm2/650m", "esmc/600m"):
                    run = json.loads((ROOT / study.zero_shot / folder / "run.json").read_text())
                    self.assertEqual(run["performance"]["sequence_window"], expected)
                    self.assertEqual(run["model"]["precision"], "float32")
                    self.assertEqual(run["model"]["scoring_method"], "masked_marginals")
                    self.assertFalse(run["environment"]["tf32"])
                feat_run = json.loads(
                    (ROOT / study.features / "esm_variant_features.parquet.run.json").read_text()
                )
                self.assertEqual(feat_run["precision"], "float32")
                self.assertFalse(feat_run["tf32"])
                with np.load(ROOT / study.features / "esm_wt.npz", allow_pickle=False) as wt:
                    self.assertEqual(wt["wt_hidden"].shape, (expected["length"], 640))
                    self.assertNotIn("window_policy", wt.files)
                    self.assertNotIn("window_policy", feat_run)
                for sup in ("baseline", "krr_rbf"):
                    metrics = json.loads((ROOT / study.supervised / sup / "metrics.json").read_text())
                    self.assertNotIn("sequence_window", metrics["validation"])

    def test_same_site_agreement_includes_conserved_assays(self):
        result = same_site_agreement(ROOT, studies=STUDIES)
        self.assertEqual(len(result), len(STUDIES))
        conserved = result.loc[[s.label for s in CONSERVED_STUDIES]]
        np.testing.assert_array_equal(conserved.sites_used, [158, 75])
        np.testing.assert_array_equal(conserved.sites_total, [158, 75])
        np.testing.assert_allclose(conserved.mean_spearman, [0.5455, 0.5848], atol=0.00005, rtol=0)

    def test_conserved_krr_selection_and_paired_comparisons(self):
        grid = {(m, a) for m in KRR_GAMMA_MULTIPLIERS for a in KRR_ALPHA_GRID}
        alpha_bounds = {min(KRR_ALPHA_GRID), max(KRR_ALPHA_GRID)}
        gamma_bounds = {min(KRR_GAMMA_MULTIPLIERS), max(KRR_GAMMA_MULTIPLIERS)}
        frame = summary(ROOT, studies=CONSERVED_STUDIES)
        pairs = paired_comparisons(frame, studies=CONSERVED_STUDIES, root=ROOT)
        for study in CONSERVED_STUDIES:
            with self.subTest(assay=study.assay_id):
                sub = pairs[pairs.assay_id == study.assay_id]
                self.assertEqual(
                    set(zip(sub.method, sub.baseline)),
                    {
                        ("zeroshot_esmc_600m", "zeroshot_masked_650m"),
                        ("krr_rbf_emb_mut_pos_delta", "ridge_emb_mut_pos_delta"),
                    },
                )
                folds = read_table(ROOT / study.folds)
                results = json.loads((ROOT / study.supervised / "krr_rbf/metrics.json").read_text())
                self.assertEqual(results["configuration"]["representations"], ["emb_mut_pos_delta"])
                method = results["methods"]["krr_rbf_emb_mut_pos_delta"]
                for fold in method["folds"]:
                    train = folds[folds.fold != fold["fold"]]
                    self.assertEqual(fold["n_train"], len(train))
                    self.assertEqual(fold["n_train_positions"], train.position.nunique())
                    splits = fold["inner_splits"]
                    self.assertEqual(len(splits), 4)
                    self.assertEqual(sum(r["n_validation"] for r in splits), len(train))
                    values = fold["inner_mse_by_params"]
                    self.assertEqual(len(values), len(grid))
                    self.assertEqual({(v["gamma_multiplier"], v["alpha"]) for v in values}, grid)
                    best = min(values, key=lambda v: v["mean_mse"])
                    self.assertEqual(fold["alpha"], best["alpha"])
                    self.assertEqual(fold["gamma_multiplier"], best["gamma_multiplier"])
                    self.assertNotIn(fold["alpha"], alpha_bounds)
                    self.assertNotIn(fold["gamma_multiplier"], gamma_bounds)


if __name__ == "__main__":
    unittest.main()
