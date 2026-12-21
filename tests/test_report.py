"""Integrity checks for the archived experiments. No network or inference."""
import copy
import json
import shutil
import tempfile
import zipfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dataclasses import replace

from bioscience_plm.data import sha256
from bioscience_plm.krr import KRR_ALPHA_GRID, KRR_GAMMA_MULTIPLIERS
from bioscience_plm.report import (
    check_folds, check_method, paired_comparisons, read_study, spearman_table, summary, tp53_comparisons,
    zero_shot_table,
)
from bioscience_plm.studies import ARCHIVE, DYR_ECOLI, STUDIES, TEM1, TP53, protein_study
from bioscience_plm.supervised import REPRESENTATIONS, read_table

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def test_archived_metrics_match_predictions(self):
        frame = summary(ROOT)
        self.assertEqual(set(frame.assay_id), {s.assay_id for s in STUDIES})
        self.assertFalse(frame.duplicated(["assay_id", "method"]).any())
        table = spearman_table(frame)
        self.assertEqual(table.columns.tolist(), [s.label for s in STUDIES])
        self.assertTrue(table.loc[["ridge_" + key for key in REPRESENTATIONS]].notna().all().all())
        self.assertTrue(frame.loc[frame.method.str.startswith("zeroshot"), "rmse_oof"].isna().all())
        self.assertTrue(frame.loc[frame.method.str.startswith("ridge_"), "mae_oof"].notna().all())
        stored = read_table(ROOT / "results/summary.csv")
        pd.testing.assert_frame_equal(stored, frame, atol=1e-12, rtol=0, check_dtype=False)

    def test_check_does_not_accept_fold_overlap_or_duplicates(self):
        folds = pd.DataFrame({"mutant": list("abcdef"), "position": [1, 2, 3, 4, 5, 1],
                              "fold": [0, 1, 2, 3, 4, 0]})
        check_folds(folds)
        with self.assertRaisesRegex(ValueError, "multiple"):
            check_folds(folds.assign(fold=[0, 1, 2, 3, 4, 1]))
        with self.assertRaisesRegex(ValueError, "identities"):
            check_folds(folds.assign(mutant=list("abcdea")))

    def test_check_rejects_bad_summary_even_with_valid_pooled_score(self):
        table, methods = read_study(TP53[-1], ROOT)
        name = "ridge_mean_local_5"
        method = copy.deepcopy(methods[name])
        method["fold_summary"]["spearman"]["std"] += 0.1
        with self.assertRaisesRegex(ValueError, "spearman"):
            check_method(table, name, method)

    def test_archived_contrasts(self):
        frame = read_table(ROOT / "results/summary.csv").set_index(["assay_id", "method"])
        pairs = read_table(ROOT / "results/contrasts.csv")
        self.assertEqual(len(pairs), 4 * len(STUDIES))
        self.assertFalse(pairs.duplicated(["assay_id", "left", "right"]).any())
        for row in pairs.itertuples():
            rho = frame.loc[row.assay_id, "spearman_oof"]
            self.assertAlmostEqual(rho[row.left] - rho[row.right], row.spearman_delta, places=12)
            self.assertEqual(row.folds_positive, sum(getattr(row, f"delta_fold_{i}") > 0 for i in range(5)))
            self.assertLess(row.low95, row.high95)
            self.assertEqual((row.replicates, row.seed), (2000, 0))

    def test_tp53_comparisons_match_archived_scores_and_intervals(self):
        frame = read_table(ROOT / "results/summary.csv")
        pairs = tp53_comparisons(frame, ROOT)
        stored = read_table(ROOT / "results/tp53/comparisons.csv")
        pd.testing.assert_frame_equal(stored, pairs, atol=1e-12, rtol=0, check_dtype=False)
        expected = {("krr_rbf_" + key, "ridge_" + key) for key in REPRESENTATIONS}
        expected.add(("zeroshot_esmc_600m", "zeroshot_masked_650m"))
        for study in TP53:
            sub = pairs[pairs.assay_id == study.assay_id]
            self.assertEqual(len(sub), len(expected))
            self.assertEqual(set(zip(sub.method, sub.baseline)), expected)
        changed = frame.copy()
        changed.loc[changed.method == "zeroshot_esmc_600m", "spearman_oof"] += 0.1
        with self.assertRaisesRegex(ValueError, "zeroshot_esmc"):
            tp53_comparisons(changed, ROOT)

    def test_tp53_krr_selection_and_split_sizes(self):
        grid = {(m, a) for m in KRR_GAMMA_MULTIPLIERS for a in KRR_ALPHA_GRID}
        for study in TP53:
            folds = read_table(ROOT / study.folds)
            results = json.loads((ROOT / study.supervised / "krr_rbf/metrics.json").read_text())
            config = results["configuration"]
            self.assertEqual(config["representations"], list(REPRESENTATIONS))
            for key in REPRESENTATIONS:
                method = results["methods"]["krr_rbf_" + key]
                for fold in method["folds"]:
                    train = folds[folds.fold != fold["fold"]]
                    self.assertEqual(fold["n_train"], len(train))
                    self.assertEqual(fold["n_train_positions"], train.position.nunique())
                    splits = fold["inner_splits"]
                    self.assertEqual(len(splits), 4)
                    self.assertEqual(sum(r["n_validation"] for r in splits), len(train))
                    self.assertEqual(sum(r["n_validation_positions"] for r in splits), train.position.nunique())
                    values = fold["inner_mse_by_params"]
                    self.assertEqual(len(values), len(grid))
                    self.assertEqual({(v["gamma_multiplier"], v["alpha"]) for v in values}, grid)
                    self.assertTrue(all(np.isfinite(v["mean_mse"]) for v in values))
                    best = min(values, key=lambda v: v["mean_mse"])
                    for param in ("alpha", "gamma", "gamma_multiplier"):
                        self.assertEqual(fold[param], best[param])
                    self.assertEqual(fold["selected_inner_mse"], best["mean_mse"])
                    self.assertAlmostEqual(fold["gamma"], best["gamma_multiplier"] / method["n_features"])

    def test_tp53_esmc_reuse_matches_only_shared_reference(self):
        primary = ROOT / TP53[0].zero_shot / "esmc/600m/predictions.csv"
        scores = read_table(primary).set_index("mutant")["esmc_score"].sort_index()
        for study in TP53:
            directory = ROOT / study.zero_shot / "esmc/600m"
            run = json.loads((directory / "run.json").read_text())
            self.assertEqual(run["model"]["scoring_method"], "masked_marginals")
            self.assertEqual(run["model"]["precision"], "float32")
            if study in TP53[1:3]:
                self.assertEqual(run["reused_from"]["source_predictions_sha256"], sha256(primary))
                other = read_table(directory / "predictions.csv").set_index("mutant")["esmc_score"]
                pd.testing.assert_series_equal(scores, other.sort_index(), check_exact=True)
            else:
                self.assertNotIn("reused_from", run)
                self.assertFalse(run["environment"]["tf32"])

    def test_p53_provenance_and_reference(self):
        source = json.loads((ROOT / "results/tp53/provenance.json").read_text())
        ref = ROOT / "data/processed/tp53/reference.csv"
        self.assertEqual(sha256(ref), source["reference_subset_sha256"])
        reference = read_table(ref).set_index("DMS_id")
        with zipfile.ZipFile(ROOT / ARCHIVE) as archive:
            for study in TP53:
                run = source["runs"][study.supervised.name]
                self.assertEqual(run["assay_id"], study.assay_id)
                self.assertEqual(sha256(ROOT / study.supervised / "baseline/metrics.json"), run["metrics_sha256"])
                for size, checksum in run["zero_shot_predictions_sha256"].items():
                    path = ROOT / study.zero_shot / "esm2" / size / "predictions.csv"
                    self.assertEqual(sha256(path), checksum)
                with archive.open(study.member) as handle:
                    data = read_table(handle)
                source_row = reference.loc[study.assay_id]
                self.assertEqual(len(data), source_row.DMS_number_single_mutants)
                np.testing.assert_array_equal(data.DMS_score_bin, data.DMS_score > source_row.DMS_binarization_cutoff)
                folds = read_table(ROOT / study.folds)
                self.assertEqual(set(data.mutant), set(folds.mutant))
                aligned = data.set_index("mutant").loc[folds.mutant]
                np.testing.assert_allclose(folds.DMS_score, aligned.DMS_score, rtol=0, atol=1e-12)

    def test_historical_package_and_paths(self):
        from tem1.data import ASSAY_ID
        from tem1.supervised import InputPaths

        self.assertEqual(ASSAY_ID, TEM1.assay_id)
        self.assertEqual(InputPaths().folds, TEM1.folds)
        self.assertEqual(len({s.features for s in TP53}), 2)

    def test_paired_comparisons_all_studies_and_reduced_protocol(self):
        frame = read_table(ROOT / "results/summary.csv")
        all_pairs = paired_comparisons(frame, studies=STUDIES, root=ROOT)
        tem1_rows = all_pairs[all_pairs.assay_id == TEM1.assay_id]
        self.assertEqual(
            set(zip(tem1_rows.method, tem1_rows.baseline)),
            {("zeroshot_esmc_600m", "zeroshot_masked_650m"), ("krr_rbf_emb_mut_pos_delta", "ridge_emb_mut_pos_delta")},
        )

        # Reduced protocol: skip 35m and 650m zero-shot, evaluate KRR on emb_mut_pos_delta only.
        reduced = replace(
            TP53[0],
            esm2_zero_shot_sizes=("150m",),
            krr_representations=("emb_mut_pos_delta",),
            esmc_comparison_baseline=None,
        )
        reduced_summary = summary(ROOT, studies=(reduced,))
        self.assertNotIn("zeroshot_masked_35m", set(reduced_summary.method))
        self.assertNotIn("zeroshot_masked_650m", set(reduced_summary.method))
        self.assertIn("zeroshot_esmc_600m", set(reduced_summary.method))
        reduced_pairs = paired_comparisons(reduced_summary, studies=(reduced,), root=ROOT)
        self.assertEqual(
            set(zip(reduced_pairs.method, reduced_pairs.baseline)),
            {("krr_rbf_emb_mut_pos_delta", "ridge_emb_mut_pos_delta")},
        )

        # Factory builds standard paths for future proteins cleanly.
        mpro = protein_study("sars2_mpro", "flynn_2022", "SARS-CoV-2 Mpro", "R1AB_SARS2_Flynn_2022")
        self.assertEqual(mpro.features, Path("features/sars2_mpro_flynn_2022_esm2_150m"))
        self.assertEqual(mpro.krr_representations, ("emb_mut_pos_delta",))

    def test_zero_shot_revision_fallback_and_mismatch_rejection(self):
        table, _ = read_study(DYR_ECOLI, ROOT)
        study_150m = replace(DYR_ECOLI, esm2_zero_shot_sizes=("150m",), archived_esmc=False)
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            shutil.copytree(ROOT / "configs", root / "configs")
            zs_dir = root / study_150m.zero_shot / "esm2/150m"
            shutil.copytree(ROOT / study_150m.zero_shot / "esm2/150m", zs_dir)
            run_path = zs_dir / "run.json"
            run = json.loads(run_path.read_text(encoding="utf-8"))
            expected_rev = run["model"]["requested_revision"]

            # Offline transformers>=5 runs may leave resolved_revision null; requested_revision must match.
            run["model"]["resolved_revision"] = None
            run_path.write_text(json.dumps(run), encoding="utf-8")
            self.assertEqual(zero_shot_table(study_150m, table, root), {})

            # Null resolved_revision with a wrong requested_revision must be rejected.
            run["model"]["requested_revision"] = "0" * 40
            run_path.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inconsistent model"):
                zero_shot_table(study_150m, table, root)

            # A mismatched non-null resolved_revision must be rejected even if requested_revision matches.
            run["model"]["requested_revision"] = expected_rev
            run["model"]["resolved_revision"] = "1" * 40
            run_path.write_text(json.dumps(run), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "inconsistent model"):
                zero_shot_table(study_150m, table, root)


if __name__ == "__main__":
    unittest.main()
