"""Regression tests for nested RBF Kernel Ridge benchmark and paired baseline comparison."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bioscience_plm.data import sha256, write_json
from bioscience_plm.krr import (
    benchmark,
    compare_with_baseline,
    fit_outer_fold,
    paired_position_bootstrap,
    resolve_baseline_dir,
    resolve_gammas,
    validate_baseline_for_data,
)
from bioscience_plm.supervised import VECTOR_COLUMNS, load_results, metric_values, prepare_tables, result_table


class KRRTests(unittest.TestCase):
    def setUp(self):
        reference = 'ACDEFGHIKL'
        self.reference = reference
        self.folds = pd.DataFrame([
            dict(
                mutant=f'{aa}{p + 1}{alt}',
                position=p + 1,
                wt_aa=aa,
                mut_aa=alt,
                fold=p % 5,
                DMS_score=float(p) + j / 5 - 1.5,
            )
            for p, aa in enumerate(reference)
            for j, alt in enumerate('MN')
        ])
        self.raw = self.folds[['mutant', 'DMS_score']].copy()
        self.raw['mutated_sequence'] = [
            reference[: r.position - 1] + r.mut_aa + reference[r.position:]
            for r in self.folds.itertuples()
        ]
        self.masked = self.folds.rename(columns={'wt_aa': 'wild_type', 'mut_aa': 'alternate'}).copy()
        self.masked['esm2_score'] = self.folds['DMS_score'] * 2
        self.features = self.folds[['mutant', 'position', 'fold']].copy()
        rng = np.random.default_rng(42)
        self.features['zeroshot'] = np.linspace(-1, 1, len(self.folds))
        for column in VECTOR_COLUMNS:
            self.features[column] = list(rng.normal(size=(len(self.folds), 4)).astype(np.float16))
        self.hidden = rng.normal(size=(10, 4))
        self.logits = np.zeros((10, 33))
        aa_ids = {aa: i + 4 for i, aa in enumerate('LAGVSERTIDPKQNFYMHWC')}
        for row, z in zip(self.folds.itertuples(), self.features['zeroshot']):
            self.logits[row.position - 1, aa_ids[row.mut_aa]] = z

    def prepare(self):
        return prepare_tables(
            folds=self.folds,
            features=self.features,
            raw=self.raw,
            masked=self.masked,
            reference=self.reference,
            wt_hidden=self.hidden,
            wt_logits=self.logits,
            expected_count=20,
            hidden_size=4,
        )

    def test_spectral_cv_matches_sklearn_kernel_ridge_exactly(self):
        data = self.prepare()
        X = data.representation('emb_mut_pos_delta')
        y = data.rows.DMS_score.to_numpy()
        positions = data.rows.position.to_numpy()
        folds = data.rows.fold.to_numpy()
        alphas = np.array([0.01, 0.5, 10.0])
        multipliers = np.array([0.1, 1.0, 4.0])
        gammas = resolve_gammas(X.shape[1], multipliers)

        with threadpool_limits(limits=1):
            test, pred, report = fit_outer_fold(X, y, positions, folds, 0, alphas, multipliers)

        train = ~test
        inner = list(GroupKFold(4).split(X[train], y[train], groups=positions[train]))
        brute = {}
        for gamma in gammas:
            for alpha in alphas:
                mses = []
                for fit_idx, val_idx in inner:
                    scaler = StandardScaler()
                    X_fit = scaler.fit_transform(X[train][fit_idx])
                    X_val = scaler.transform(X[train][val_idx])
                    y_fit = y[train][fit_idx]
                    y_mean = float(np.mean(y_fit))
                    kr = KernelRidge(alpha=float(alpha), kernel='rbf', gamma=float(gamma))
                    kr.fit(X_fit, y_fit - y_mean)
                    val_pred = y_mean + kr.predict(X_val)
                    mses.append(float(np.mean((val_pred - y[train][val_idx]) ** 2)))
                brute[(float(alpha), float(gamma))] = float(np.mean(mses))

        for entry in report['inner_mse_by_params']:
            expected = brute[(entry['alpha'], entry['gamma'])]
            self.assertAlmostEqual(entry['mean_mse'], expected, places=9)

        best_alpha, best_gamma = min(brute, key=brute.get)
        self.assertEqual(report['alpha'], best_alpha)
        self.assertEqual(report['gamma'], best_gamma)

        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[train])
        X_te = scaler.transform(X[test])
        y_mean = float(np.mean(y[train]))
        kr = KernelRidge(alpha=best_alpha, kernel='rbf', gamma=best_gamma)
        kr.fit(X_tr, y[train] - y_mean)
        expected_pred = y_mean + kr.predict(X_te)
        np.testing.assert_allclose(pred, expected_pred, atol=1e-9, rtol=0)

    def test_outer_test_targets_cannot_affect_hyperparams_or_predictions(self):
        data = self.prepare()
        X = data.representation('emb_mut_pos_delta')
        y = data.rows.DMS_score.to_numpy()
        positions = data.rows.position.to_numpy()
        folds = data.rows.fold.to_numpy()

        with threadpool_limits(limits=1):
            test, pred, report = fit_outer_fold(X, y, positions, folds, 0, [0.1, 10.0], [0.5, 2.0])
            changed = y.copy()
            changed[test] = 100.0 + np.arange(test.sum())
            _, pred_changed, report_changed = fit_outer_fold(X, changed, positions, folds, 0, [0.1, 10.0], [0.5, 2.0])

        np.testing.assert_array_equal(pred, pred_changed)
        self.assertEqual(report['alpha'], report_changed['alpha'])
        self.assertEqual(report['gamma'], report_changed['gamma'])
        self.assertEqual(report['inner_mse_by_params'], report_changed['inner_mse_by_params'])

    def test_scaler_fits_only_inner_training_rows_then_outer_training(self):
        data = self.prepare()
        X = data.representation('emb_mut_pos_delta').copy()
        X[:, 0] = np.arange(len(X))
        folds = data.rows.fold.to_numpy()
        seen = []

        class RecordingScaler(StandardScaler):
            def fit(self, X_in, y=None, sample_weight=None):
                seen.append(set(X_in[:, 0]))
                return super().fit(X_in, y, sample_weight=sample_weight)

        with patch('bioscience_plm.krr.StandardScaler', RecordingScaler), threadpool_limits(limits=1):
            fit_outer_fold(
                X,
                data.rows.DMS_score.to_numpy(),
                data.rows.position.to_numpy(),
                folds,
                0,
                [0.1, 10.0],
                [0.5, 2.0],
            )
        outer_train = set(np.flatnonzero(folds != 0))
        self.assertEqual(len(seen), 5)  # 4 inner splits + 1 outer refit.
        self.assertTrue(all(rows < outer_train for rows in seen[:-1]))
        self.assertEqual(seen[-1], outer_train)

    def test_oof_complete_and_compatible_with_supervised_loader(self):
        data = self.prepare()
        predictions, reports, _ = benchmark(
            data,
            ('emb_mut_pos_delta',),
            alphas=[0.1, 10.0],
            gamma_multipliers=[0.5, 2.0],
            threads=1,
        )
        self.assertEqual(predictions.mutant.tolist(), self.folds.mutant.tolist())
        self.assertTrue(np.isfinite(predictions.select_dtypes('number')).all().all())
        report = reports['krr_rbf_emb_mut_pos_delta']
        self.assertEqual(report['kind'], 'krr_rbf')
        self.assertEqual(
            metric_values(predictions.DMS_score, predictions['krr_rbf_emb_mut_pos_delta'], True),
            report['oof_metrics'],
        )

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            predictions.to_csv(out / 'predictions.csv', index=False)
            payload = dict(
                status='complete',
                validation=data.validation,
                methods=reports,
                predictions_sha256=sha256(out / 'predictions.csv'),
            )
            write_json(out / 'metrics.json', payload)
            loaded_preds, loaded_res = load_results(out)
            table = result_table(loaded_res)
            self.assertEqual(len(loaded_preds), 20)
            self.assertIn('krr_rbf_emb_mut_pos_delta', table.index)

    def test_paired_position_bootstrap_and_baseline_comparison(self):
        y = self.folds.DMS_score.to_numpy()
        positions = self.folds.position.to_numpy()
        pred = y * 0.8 + 0.1
        same = paired_position_bootstrap(y, positions, pred, pred, replicates=50, seed=0)
        self.assertEqual(same['delta'], {'spearman': 0.0, 'rmse': 0.0, 'mae': 0.0})
        for ci in same['delta_ci95'].values():
            self.assertEqual(ci, [0.0, 0.0])

        pred_b = y * 0.5
        a = paired_position_bootstrap(y, positions, pred, pred_b, replicates=50, seed=0)
        b = paired_position_bootstrap(y, positions, pred, pred_b, replicates=50, seed=0)
        self.assertEqual(a, b)

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            krr_df = self.folds[['mutant', 'position', 'fold', 'DMS_score']].copy()
            krr_df['krr_rbf_emb_mut_pos_delta'] = pred
            base_df = self.folds[['mutant', 'position', 'fold', 'DMS_score']].copy()
            base_df['ridge_emb_mut_pos_delta'] = pred_b
            base_df.to_csv(base_dir / 'predictions.csv', index=False, lineterminator='\n')
            write_json(
                base_dir / 'metrics.json',
                dict(
                    status='complete',
                    validation=dict(n_variants=len(base_df)),
                    predictions_sha256=sha256(base_dir / 'predictions.csv'),
                ),
            )
            comp = compare_with_baseline(krr_df, base_dir, ('emb_mut_pos_delta',), replicates=50, seed=0)
            self.assertIn('emb_mut_pos_delta', comp['comparisons'])

            bad_df = krr_df.copy()
            bad_df.loc[0, 'DMS_score'] = 999.0
            with self.assertRaises(ValueError):
                compare_with_baseline(bad_df, base_dir, ('emb_mut_pos_delta',), replicates=50, seed=0)

            # A CRLF-converted baseline no longer matches its recorded checksum and is rejected.
            crlf_bytes = (base_dir / 'predictions.csv').read_bytes().replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
            (base_dir / 'predictions.csv').write_bytes(crlf_bytes)
            with self.assertRaises(ValueError):
                compare_with_baseline(krr_df, base_dir, ('emb_mut_pos_delta',), replicates=50, seed=0)

    def test_resolve_baseline_dir_and_eager_validation(self):
        # Non-TEM-1 runs must never silently default to TEM-1's archived baseline.
        self.assertIsNone(resolve_baseline_dir(None, False, 'NON_TEM1_ASSAY_2026'))
        self.assertIsNone(resolve_baseline_dir(None, True, 'BLAT_ECOLX_Stiffler_2015'))

        data = self.prepare()
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            base_df = self.folds[['mutant', 'position', 'fold', 'DMS_score']].copy()
            base_df['ridge_emb_mut_pos_delta'] = self.folds['DMS_score'] * 0.5
            base_df.to_csv(base_dir / 'predictions.csv', index=False, lineterminator='\n')
            write_json(
                base_dir / 'metrics.json',
                dict(
                    status='complete',
                    assay_id=data.assay_id,
                    validation=dict(n_variants=len(base_df)),
                    predictions_sha256=sha256(base_dir / 'predictions.csv'),
                ),
            )
            validate_baseline_for_data(data, base_dir, ('emb_mut_pos_delta',))

            # Missing requested representation fails eagerly.
            with self.assertRaisesRegex(ValueError, 'none of the requested'):
                validate_baseline_for_data(data, base_dir, ('mean_pooled',))

            # Wrong assay_id fails eagerly.
            write_json(
                base_dir / 'metrics.json',
                dict(
                    status='complete',
                    assay_id='OTHER_ASSAY_2026',
                    validation=dict(n_variants=len(base_df)),
                    predictions_sha256=sha256(base_dir / 'predictions.csv'),
                ),
            )
            with self.assertRaisesRegex(ValueError, 'assay_id'):
                validate_baseline_for_data(data, base_dir, ('emb_mut_pos_delta',))

    def test_device_validation_and_cuda_parity_if_available(self):
        data = self.prepare()
        X = data.representation('emb_mut_pos_delta')
        y = data.rows.DMS_score.to_numpy()
        positions = data.rows.position.to_numpy()
        folds = data.rows.fold.to_numpy()
        with self.assertRaisesRegex(ValueError, 'Unsupported KRR device'):
            fit_outer_fold(X, y, positions, folds, 0, [0.1, 10.0], [0.5, 2.0], device='tpu')

        import torch
        if torch.cuda.is_available():
            with threadpool_limits(limits=1):
                _, pred_cpu, rep_cpu = fit_outer_fold(X, y, positions, folds, 0, [0.1, 10.0], [0.5, 2.0], device='cpu')
                _, pred_gpu, rep_gpu = fit_outer_fold(X, y, positions, folds, 0, [0.1, 10.0], [0.5, 2.0], device='cuda')
            np.testing.assert_allclose(pred_gpu, pred_cpu, atol=1e-9, rtol=0)
            self.assertEqual(rep_gpu['alpha'], rep_cpu['alpha'])
            self.assertEqual(rep_gpu['gamma'], rep_cpu['gamma'])
            for a, b in zip(rep_cpu['inner_mse_by_params'], rep_gpu['inner_mse_by_params']):
                self.assertAlmostEqual(a['mean_mse'], b['mean_mse'], places=9)


if __name__ == '__main__':
    unittest.main()
