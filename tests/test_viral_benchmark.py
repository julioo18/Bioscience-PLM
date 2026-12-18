"""Integrity of the archived viral experiments (SARS-CoV-2, Influenza A HA, HIV-1 Rev)."""
import json
import unittest
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from bioscience_plm.calm1 import same_site_agreement
from bioscience_plm.data import sha256
from bioscience_plm.folds import assign_position_folds, load_position_fold_map
from bioscience_plm.krr import KRR_ALPHA_GRID, KRR_GAMMA_MULTIPLIERS
from bioscience_plm.report import check_folds, paired_comparisons, summary
from bioscience_plm.spike import matched_summary
from bioscience_plm.studies import ARCHIVE, HIV1_REV, INFA_HA, SARS2_MPRO, SARS2_SPIKE, STUDIES
from bioscience_plm.supervised import read_table

ROOT = Path(__file__).resolve().parents[1]
REFERENCE_SARS2 = ROOT / "data/processed/viral_reference.csv"
REFERENCE_EXTENDED = ROOT / "data/processed/viral_extended_reference.csv"
SPIKE_POSITION_MAP = ROOT / "data/processed/sars2_spike/position_folds.csv"
SARS2_STUDIES = (SARS2_MPRO, *SARS2_SPIKE)
EXTENDED_VIRAL_STUDIES = (INFA_HA, HIV1_REV)
VIRAL_STUDIES = (*SARS2_STUDIES, *EXTENDED_VIRAL_STUDIES)


class ViralBenchmarkTests(unittest.TestCase):
    def test_published_targets_and_fixed_folds(self):
        ref_groups = (
            (REFERENCE_SARS2, SARS2_STUDIES),
            (REFERENCE_EXTENDED, EXTENDED_VIRAL_STUDIES),
        )
        shared = load_position_fold_map(SPIKE_POSITION_MAP)
        self.assertEqual(shared, assign_position_folds(list(range(331, 532)), seed=0))

        with zipfile.ZipFile(ROOT / ARCHIVE) as archive:
            for ref_path, group in ref_groups:
                reference = read_table(ref_path).set_index("DMS_id")
                self.assertTrue(reference.index.is_unique)
                self.assertEqual(set(reference.index), {s.assay_id for s in group})
                ref_sha = sha256(ref_path)
                for study in group:
                    with self.subTest(assay=study.assay_id), archive.open(study.member) as handle:
                        original = read_table(handle).set_index("mutant")
                        self.assertTrue(original.index.is_unique)
                        folds = read_table(ROOT / study.folds)
                        check_folds(folds)
                        metadata = json.loads((ROOT / study.folds.with_suffix(".csv.meta.json")).read_text())
                        self.assertEqual(metadata["folds_sha256"], sha256(ROOT / study.folds))
                        manifest = ROOT / study.zero_shot / "esm2/150m/input_manifest.json"
                        checksums = json.loads(manifest.read_text())["sha256"]
                        self.assertEqual(checksums["DMS_substitutions.csv"], ref_sha)
                        self.assertEqual(checksums[f"{study.assay_id}.csv"], metadata["assay_sha256"])
                        self.assertEqual(len(folds), reference.loc[study.assay_id, "DMS_number_single_mutants"])
                        self.assertEqual(set(folds.mutant), set(original.index))
                        np.testing.assert_allclose(
                            folds.DMS_score, original.loc[folds.mutant, "DMS_score"], rtol=0, atol=1e-12
                        )
                        if study in SARS2_SPIKE:
                            expected = shared
                            self.assertEqual(metadata["position_map_from_sha256"], sha256(SPIKE_POSITION_MAP))
                        else:
                            expected = assign_position_folds(folds.position.tolist(), seed=0)
                        np.testing.assert_array_equal(folds.fold, folds.position.map(expected))

    def test_viral_sequence_window_metadata(self):
        expected_by_study = {
            SARS2_MPRO: {
                "policy": "forbid", "windowed": False, "start": 1, "end": 306, "length": 306, "full_length": 306
            },
            SARS2_SPIKE[0]: {
                "policy": "centered_1022", "windowed": True, "start": 1, "end": 1022, "length": 1022, "full_length": 1273
            },
            SARS2_SPIKE[1]: {
                "policy": "centered_1022", "windowed": True, "start": 1, "end": 1022, "length": 1022, "full_length": 1273
            },
            INFA_HA: {
                "policy": "forbid", "windowed": False, "start": 1, "end": 565, "length": 565, "full_length": 565
            },
            HIV1_REV: {
                "policy": "forbid", "windowed": False, "start": 1, "end": 116, "length": 116, "full_length": 116
            },
        }
        for study, expected in expected_by_study.items():
            with self.subTest(assay=study.assay_id):
                for folder in ("esm2/150m", "esm2/650m", "esmc/600m"):
                    run = json.loads((ROOT / study.zero_shot / folder / "run.json").read_text())
                    self.assertEqual(run["performance"]["sequence_window"], expected)
                feat_run = json.loads(
                    (ROOT / study.features / "esm_variant_features.parquet.run.json").read_text()
                )
                with np.load(ROOT / study.features / "esm_wt.npz", allow_pickle=False) as wt:
                    self.assertEqual(wt["wt_hidden"].shape, (expected["length"], 640))
                    if expected["windowed"]:
                        self.assertEqual(str(wt["window_policy"]), expected["policy"])
                        self.assertEqual(int(wt["window_start"]), expected["start"])
                        self.assertEqual(int(wt["window_end"]), expected["end"])
                        self.assertEqual(int(wt["full_reference_length"]), expected["full_length"])
                        self.assertEqual(feat_run["window_policy"], expected["policy"])
                        self.assertEqual(feat_run["window_start"], expected["start"])
                        self.assertEqual(feat_run["window_end"], expected["end"])
                    else:
                        self.assertNotIn("window_policy", wt.files)
                        self.assertNotIn("window_policy", feat_run)
                for sup in ("baseline", "krr_rbf"):
                    metrics = json.loads((ROOT / study.supervised / sup / "metrics.json").read_text())
                    if expected["windowed"]:
                        self.assertEqual(
                            metrics["validation"]["sequence_window"],
                            {k: expected[k] for k in ("start", "end", "length", "full_length")},
                        )
                    else:
                        self.assertNotIn("sequence_window", metrics["validation"])

    def test_spike_overlap_and_shared_zero_shot_predictions(self):
        reference = read_table(REFERENCE_SARS2).set_index("DMS_id")
        self.assertEqual(reference.loc[[s.assay_id for s in SARS2_SPIKE], "target_seq"].nunique(), 1)
        self.assertEqual(len(reference.loc[SARS2_SPIKE[0].assay_id, "target_seq"]), 1273)

        a, b = [read_table(ROOT / s.folds) for s in SARS2_SPIKE]
        self.assertEqual(set(a.position), set(range(331, 532)))
        self.assertEqual(set(b.position), set(range(331, 532)))
        pairs = a.merge(b, on="mutant", validate="one_to_one")
        self.assertEqual((len(pairs), pairs.position_x.nunique()), (3797, 201))
        np.testing.assert_array_equal(pairs.position_x, pairs.position_y)
        np.testing.assert_array_equal(pairs.fold_x, pairs.fold_y)
        self.assertAlmostEqual(
            pairs.DMS_score_x.corr(pairs.DMS_score_y, method="spearman"), 0.7377, places=4
        )

        for folder, col in (("esm2/150m", "esm2_score"), ("esm2/650m", "esm2_score"), ("esmc/600m", "esmc_score")):
            pa = read_table(ROOT / SARS2_SPIKE[0].zero_shot / folder / "predictions.csv")
            pb = read_table(ROOT / SARS2_SPIKE[1].zero_shot / folder / "predictions.csv")
            merged = pa.merge(pb, on="mutant", validate="one_to_one", suffixes=("_b", "_e"))
            self.assertEqual(len(merged), 3797)
            np.testing.assert_allclose(merged[f"{col}_b"], merged[f"{col}_e"], rtol=0, atol=1e-12)

    def test_spike_matched_spearman_uses_only_shared_variants(self):
        scores, agreement = matched_summary(ROOT)
        a, b = [read_table(ROOT / s.folds) for s in SARS2_SPIKE]
        pairs = a.merge(b, on="mutant", validate="one_to_one")
        self.assertAlmostEqual(agreement, pairs.DMS_score_x.corr(pairs.DMS_score_y, method="spearman"), places=12)
        self.assertEqual(scores.shape, (12, 2))
        self.assertTrue(np.isfinite(scores.to_numpy()).all())
        for folder, col, method in (
            ("esm2/650m", "esm2_score", "zeroshot_masked_650m"),
            ("esmc/600m", "esmc_score", "zeroshot_esmc_600m"),
        ):
            tables = [read_table(ROOT / s.zero_shot / folder / "predictions.csv") for s in SARS2_SPIKE]
            joined = tables[0].merge(tables[1], on="mutant", validate="one_to_one",
                                     suffixes=("_binding", "_expression"))
            for column in ("binding", "expression"):
                expected = spearmanr(joined[f"DMS_score_{column}"], joined[f"{col}_{column}"]).statistic
                self.assertAlmostEqual(scores.loc[method, column], expected, places=12)

    def test_same_site_agreement_includes_viral_assays(self):
        result = same_site_agreement(ROOT, studies=STUDIES)
        self.assertEqual(len(result), len(STUDIES))
        viral = result.loc[[s.label for s in VIRAL_STUDIES]]
        np.testing.assert_array_equal(viral.sites_used, [303, 201, 201, 564, 113])
        np.testing.assert_array_equal(viral.sites_total, [303, 201, 201, 564, 113])
        np.testing.assert_allclose(
            viral.mean_spearman, [0.6675, 0.7065, 0.6976, 0.5794, 0.3235], atol=0.00005, rtol=0
        )

    def test_viral_krr_selection_and_paired_comparisons(self):
        grid = {(m, a) for m in KRR_GAMMA_MULTIPLIERS for a in KRR_ALPHA_GRID}
        alpha_bounds = {min(KRR_ALPHA_GRID), max(KRR_ALPHA_GRID)}
        gamma_bounds = {min(KRR_GAMMA_MULTIPLIERS), max(KRR_GAMMA_MULTIPLIERS)}
        frame = summary(ROOT, studies=VIRAL_STUDIES)
        pairs = paired_comparisons(frame, studies=VIRAL_STUDIES, root=ROOT)
        for study in VIRAL_STUDIES:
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
