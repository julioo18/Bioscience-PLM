"""Reproduce the two p53 partitions from archived OOF predictions."""
from pathlib import Path
import unittest

import numpy as np
from scipy.stats import spearmanr

from bioscience_plm.studies import TP53
from bioscience_plm.supervised import read_table
from bioscience_plm.tp53_regions import _giacomelli_blocks, regional_analysis


ROOT = Path(__file__).resolve().parents[1]


class TP53RegionTests(unittest.TestCase):
    def test_archived_partitions_and_spearman(self):
        stored = read_table(ROOT / "results/tp53/regions.csv")
        self.assertEqual(len(stored), 6)
        for study in TP53[:3]:
            table = read_table(ROOT / study.supervised / "baseline/predictions.csv")
            rows = stored.loc[stored.assay_id == study.assay_id]
            self.assertCountEqual(rows.dbd_start, [95, 102])
            for row in rows.itertuples():
                self.assertEqual((row.dbd_end, row.replicates, row.seed), (292, 2000, 0))
                mask = table.position.between(row.dbd_start, 292)
                self.assertEqual(mask.sum(), (293 - row.dbd_start) * 19)
                for region, part in (("inside", table[mask]), ("outside", table[~mask])):
                    self.assertEqual(getattr(row, region + "_n_sites"), part.position.nunique())
                    self.assertEqual(getattr(row, region + "_n_variants"), len(part))
                    site = spearmanr(part.DMS_score, part.ridge_emb_mut_pos).statistic
                    window = spearmanr(part.DMS_score, part.ridge_mean_local_20).statistic
                    self.assertAlmostEqual(getattr(row, region + "_rho_site"), site, places=12)
                    self.assertAlmostEqual(getattr(row, region + "_rho_window20"), window, places=12)
                    self.assertAlmostEqual(getattr(row, region + "_delta"), window - site, places=12)
                self.assertAlmostEqual(row.outside_minus_inside, row.outside_delta - row.inside_delta, places=12)

    def test_paired_bootstrap_against_direct_scipy_with_repeated_sites(self):
        # Cross the batch boundary and recompute each draw independently of rankdata.
        n = 51
        frame = regional_analysis(ROOT, replicates=n)
        table = read_table(ROOT / TP53[0].supervised / "baseline/predictions.csv")
        values = table[["DMS_score", "ridge_emb_mut_pos", "ridge_mean_local_20"]].to_numpy()
        groups = table.groupby("position").indices
        for row in frame[frame.assay_id == TP53[0].assay_id].itertuples():
            rng = np.random.default_rng(0)
            samples = {}
            for region in ("inside", "outside"):
                sites = [p for p in sorted(groups) if (row.dbd_start <= p <= 292) == (region == "inside")]
                deltas = []
                for _ in range(n):
                    draw = rng.choice(sites, len(sites))
                    ids = np.concatenate([groups[p] for p in draw])
                    rho = spearmanr(values[ids]).statistic
                    deltas.append(rho[0, 2] - rho[0, 1])
                samples[region] = np.array(deltas)
            samples["contrast"] = samples["outside"] - samples["inside"]
            for name, draws in samples.items():
                actual = [getattr(row, name + "_low95"), getattr(row, name + "_high95")]
                np.testing.assert_allclose(actual, np.percentile(draws, [2.5, 97.5]), atol=1e-12, rtol=0)

    def test_reject_incomplete_or_misplaced_sites(self):
        table = read_table(ROOT / TP53[0].supervised / "baseline/predictions.csv")
        with self.assertRaisesRegex(ValueError, "19 substitutions"):
            _giacomelli_blocks(table.iloc[1:])
        table.loc[table.position == 95, "position"] = 102
        with self.assertRaisesRegex(ValueError, "19 substitutions"):
            _giacomelli_blocks(table)
