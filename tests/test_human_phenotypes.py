"""Integrity of the archived CALM1 and CYP2C9 experiments."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from bioscience_plm.calm1 import same_site_agreement, target_sensitivity
from bioscience_plm.cyp2c9 import matched_summary
from bioscience_plm.data import sha256
from bioscience_plm.folds import assign_position_folds, load_position_fold_map
from bioscience_plm.report import check_folds
from bioscience_plm.studies import ARCHIVE, CALM1, CYP2C9
from bioscience_plm.supervised import read_table

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "data/processed/human_reference.csv"
POSITION_MAP = ROOT / "data/processed/cyp2c9/position_folds.csv"


class HumanPhenotypesTests(unittest.TestCase):
    def test_calm1_target_sensitivity_keeps_proteingym_scores(self):
        scores, count = target_sensitivity(ROOT)
        self.assertEqual(count, 487)
        for model, folder in (("ESM-2 150M", "esm2/150m"), ("ESM-2 650M", "esm2/650m"),
                              ("ESM-C 600M", "esmc/600m")):
            metrics = json.loads((ROOT / CALM1.zero_shot / folder / "metrics.json").read_text())
            self.assertAlmostEqual(scores.loc[model, "spearman_original"], metrics["spearman_rho"], places=12)
        np.testing.assert_allclose(scores.spearman_flipped, [0.253084, 0.266533, 0.361881], atol=1e-6)

    def test_calm1_published_scores_are_joined_by_id_and_checked(self):
        src = CALM1.folds.parent / "weile_2017_scores.csv"
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            (root / src.parent).mkdir(parents=True)
            (root / CALM1.folds).write_bytes((ROOT / CALM1.folds).read_bytes())
            published = read_table(ROOT / src).iloc[::-1].copy()
            published.iloc[0, published.columns.get_loc("flipped_score")] += 0.1
            published.to_csv(root / src, index=False)
            with self.assertRaisesRegex(ValueError, "Weile"):
                target_sensitivity(root)
            published.iloc[1:].to_csv(root / src, index=False)
            with self.assertRaisesRegex(ValueError, "variant set"):
                target_sensitivity(root)

    def test_same_site_agreement_is_descriptive_and_reproducible(self):
        result = same_site_agreement(ROOT)
        np.testing.assert_array_equal(result.sites_used, [148, 465, 480, 393, 393, 393, 186])
        np.testing.assert_array_equal(result.sites_total, [148, 477, 486, 393, 393, 393, 190])
        np.testing.assert_allclose(result.mean_spearman,
                                   [0.0931, 0.5530, 0.4632, 0.7707, 0.5233, 0.5466, 0.4925],
                                   atol=0.00005, rtol=0)

    def test_published_targets_and_fixed_folds(self):
        reference = read_table(REFERENCE).set_index("DMS_id")
        self.assertTrue(reference.index.is_unique)
        studies = (CALM1, *CYP2C9)
        self.assertEqual(set(reference.index), {s.assay_id for s in studies})
        shared = load_position_fold_map(POSITION_MAP)
        self.assertEqual(shared, assign_position_folds(list(range(1, 491)), seed=0))
        with zipfile.ZipFile(ROOT / ARCHIVE) as archive:
            for study in studies:
                with self.subTest(assay=study.assay_id), archive.open(study.member) as handle:
                    original = read_table(handle).set_index("mutant")
                    self.assertTrue(original.index.is_unique)
                    folds = read_table(ROOT / study.folds)
                    check_folds(folds)
                    metadata = json.loads((ROOT / study.folds.with_suffix(".csv.meta.json")).read_text())
                    self.assertEqual(metadata["folds_sha256"], sha256(ROOT / study.folds))
                    manifest = ROOT / study.zero_shot / "esm2/150m/input_manifest.json"
                    checksums = json.loads(manifest.read_text())["sha256"]
                    self.assertEqual(checksums["DMS_substitutions.csv"], sha256(REFERENCE))
                    self.assertEqual(checksums[f"{study.assay_id}.csv"], metadata["assay_sha256"])
                    self.assertEqual(len(folds), reference.loc[study.assay_id, "DMS_number_single_mutants"])
                    self.assertEqual(set(folds.mutant), set(original.index))
                    np.testing.assert_allclose(folds.DMS_score, original.loc[folds.mutant, "DMS_score"],
                                               rtol=0, atol=1e-12)
                    expected = shared
                    if study == CALM1:
                        expected = assign_position_folds(folds.position.tolist(), seed=0)
                    else:
                        self.assertEqual(metadata["position_map_from_sha256"], sha256(POSITION_MAP))
                    np.testing.assert_array_equal(folds.fold, folds.position.map(expected))

    def test_cyp2c9_overlap(self):
        reference = read_table(REFERENCE).set_index("DMS_id")
        self.assertEqual(reference.loc[[s.assay_id for s in CYP2C9], "target_seq"].nunique(), 1)
        a, b = [read_table(ROOT / s.folds) for s in CYP2C9]
        self.assertEqual(len(set(a.position) & set(b.position)), 473)
        pairs = a.merge(b, on="mutant", validate="one_to_one")
        self.assertEqual((len(pairs), pairs.position_x.nunique()), (4421, 464))
        np.testing.assert_array_equal(pairs.position_x, pairs.position_y)
        np.testing.assert_array_equal(pairs.fold_x, pairs.fold_y)
        self.assertAlmostEqual(pairs.DMS_score_x.corr(pairs.DMS_score_y, method="spearman"), 0.7486963986)

    def test_matched_spearman_uses_only_shared_variants(self):
        scores, agreement = matched_summary(ROOT)
        self.assertAlmostEqual(agreement, 0.7486963986)
        self.assertEqual(scores.shape, (12, 2))
        self.assertTrue(np.isfinite(scores.to_numpy()).all())
        tables = [read_table(ROOT / s.zero_shot / "esm2/650m/predictions.csv") for s in CYP2C9]
        pairs = tables[0].merge(tables[1], on="mutant", validate="one_to_one",
                                suffixes=("_activity", "_abundance"))
        for column in ("activity", "abundance"):
            expected = spearmanr(pairs[f"DMS_score_{column}"], pairs[f"esm2_score_{column}"]).statistic
            self.assertAlmostEqual(scores.loc["zeroshot_masked_650m", column], expected, places=12)
