"""Identity, grouping, nested selection and OOF evaluation regression checks."""
import hashlib
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from bioscience_plm import cli
from bioscience_plm.compare import compare
from bioscience_plm.download import prepare_data
from bioscience_plm.supervised import (
    CHECKPOINT,
    InputPaths,
    REVISION,
    VECTOR_COLUMNS,
    benchmark,
    fit_outer_fold,
    load_inputs,
    metric_values,
    prepare_tables,
    summarize,
)


class SupervisedTests(unittest.TestCase):
    def setUp(self):
        reference = 'ACDEFGHIKL'
        self.reference = reference
        self.folds = pd.DataFrame([
            dict(mutant=f'{aa}{p+1}{alt}', position=p+1, wt_aa=aa, mut_aa=alt,
                 fold=p % 5, DMS_score=float(p) + j / 5)
            for p, aa in enumerate(reference) for j, alt in enumerate('MN')])
        self.raw = self.folds[['mutant', 'DMS_score']].copy()
        self.raw['mutated_sequence'] = [reference[:r.position-1] + r.mut_aa + reference[r.position:]
                                        for r in self.folds.itertuples()]
        self.masked = self.folds.rename(columns={'wt_aa':'wild_type','mut_aa':'alternate'}).copy()
        self.masked['esm2_score'] = self.folds['DMS_score'] * 2
        self.features = self.folds[['mutant','position','fold']].copy()
        rng = np.random.default_rng(42)
        self.features['zeroshot'] = np.linspace(-1, 1, len(self.folds))
        for column in VECTOR_COLUMNS:
            self.features[column] = list(rng.normal(size=(len(self.folds), 4)).astype(np.float16))
        self.hidden = rng.normal(size=(10, 4))
        self.logits = np.zeros((10, 33))
        aa_ids = {aa: i+4 for i,aa in enumerate('LAGVSERTIDPKQNFYMHWC')}
        for row,z in zip(self.folds.itertuples(),self.features['zeroshot']):
            self.logits[row.position-1,aa_ids[row.mut_aa]] = z

    def prepare(self, **changes):
        tables = dict(folds=self.folds, features=self.features, raw=self.raw,
                      masked=self.masked, reference=self.reference,
                      wt_hidden=self.hidden, wt_logits=self.logits, expected_count=20, hidden_size=4)
        tables.update(changes)
        return prepare_tables(**tables)

    def test_all_tables_reordered_by_mutant(self):
        prepared = self.prepare(features=self.features.sample(frac=1,random_state=1),
                                raw=self.raw.sample(frac=1,random_state=2),
                                masked=self.masked.sample(frac=1,random_state=3))
        self.assertEqual(prepared.rows.mutant.tolist(), self.folds.mutant.tolist())
        np.testing.assert_array_equal(prepared.rows.zeroshot_wt, self.features.zeroshot)
        np.testing.assert_array_equal(prepared.representation('emb_mut_pos_delta')[:,4:],
            prepared.matrices['emb_mut_pos']-self.hidden[self.folds.position.to_numpy()-1])

    def test_global_representation_extends_position_and_delta_blocks(self):
        prepared = self.prepare(features=self.features.sample(frac=1, random_state=11))
        paired = prepared.representation('emb_mut_pos_delta')
        extended = prepared.representation('emb_mut_pos_delta_mean_pooled')
        self.assertEqual(extended.shape, (20, 12))  # Three blocks of hidden size 4.
        np.testing.assert_array_equal(extended[:, :8], paired)
        np.testing.assert_array_equal(extended[:, 8:], np.stack(self.features['mean_pooled']))

    def test_missing_duplicate_and_nonfinite_rejected_without_filtering(self):
        cases = [self.features.iloc[:-1], pd.concat([self.features,self.features.iloc[:1]])]
        bad = self.features.copy(); bad.loc[0,'zeroshot'] = np.nan; cases.append(bad)
        bad = self.features.copy(); bad['DMS_score'] = self.folds.DMS_score; bad.loc[0,'DMS_score'] = np.nan; cases.append(bad)
        for features in cases:
            with self.subTest(), self.assertRaises(ValueError):self.prepare(features=features)

    def test_target_position_fold_and_sequence_mismatches_rejected(self):
        for name,column,value in [('raw','DMS_score',99.),('masked','DMS_score',99.),
                                  ('features','position',2),('features','fold',1),
                                  ('raw','mutated_sequence','ACDEFGHIKL')]:
            table = getattr(self,name).copy();table.loc[0,column]=value
            with self.subTest(name=name,column=column), self.assertRaises(ValueError):
                self.prepare(**{name:table})
        folds=self.folds.copy();folds.loc[0,'fold']=1
        with self.assertRaisesRegex(ValueError,'more than one fold'):self.prepare(folds=folds)

    def test_noninteger_positions_and_malformed_embeddings_rejected(self):
        folds=self.folds.copy();folds['position']=folds['position'].astype(float);folds.loc[0,'position']=1.5
        with self.assertRaises(ValueError):self.prepare(folds=folds)
        features=self.features.copy();features.at[0,'emb_mut_pos']=np.zeros(3)
        with self.assertRaises(ValueError):self.prepare(features=features)

    def test_outer_test_targets_cannot_affect_alpha_or_predictions(self):
        data=self.prepare();X=data.representation('emb_mut_pos')
        y=data.rows.DMS_score.to_numpy();positions=data.rows.position.to_numpy();folds=data.rows.fold.to_numpy()
        with threadpool_limits(limits=1):
            test,pred,report=fit_outer_fold(X,y,positions,folds,0,[.1,10.])
            changed=y.copy();changed[test]=100 + np.arange(test.sum())
            _,pred_changed,report_changed=fit_outer_fold(X,changed,positions,folds,0,[.1,10.])
        np.testing.assert_array_equal(pred,pred_changed)
        self.assertEqual(report['alpha'],report_changed['alpha'])
        self.assertEqual(report['inner_mse_by_alpha'],report_changed['inner_mse_by_alpha'])
        self.assertAlmostEqual(report['selected_inner_mse'],min(r['mean_mse'] for r in report['inner_mse_by_alpha']))
        self.assertEqual(len(report['inner_splits']),4)

    def test_scaler_fits_only_inner_training_rows_then_outer_training(self):
        data = self.prepare()
        X = data.representation('emb_mut_pos').copy()
        X[:, 0] = np.arange(len(X))  # Unique row marker, visible in scaler.fit.
        folds = data.rows.fold.to_numpy()
        seen = []

        class RecordingScaler(StandardScaler):
            def fit(self, X, y=None, sample_weight=None):
                seen.append(set(X[:, 0]))
                return super().fit(X, y, sample_weight=sample_weight)

        with patch('bioscience_plm.supervised.StandardScaler', RecordingScaler), threadpool_limits(limits=1):
            fit_outer_fold(X, data.rows.DMS_score.to_numpy(), data.rows.position.to_numpy(),
                           folds, 0, [.1, 10.])
        outer_train = set(np.flatnonzero(folds != 0))
        self.assertEqual(len(seen), 9)  # 2 alphas x 4 inner fits, plus outer refit.
        self.assertTrue(all(rows < outer_train for rows in seen[:-1]))
        self.assertEqual(seen[-1], outer_train)

    def test_oof_complete_and_summary_separates_fold_mean_from_pooled(self):
        data=self.prepare()
        predictions,reports,_=benchmark(data,('mean_pooled','emb_mut_pos_delta_mean_pooled'),[.1,10.],1)
        self.assertEqual(predictions.mutant.tolist(),self.folds.mutant.tolist())
        self.assertTrue(np.isfinite(predictions.select_dtypes('number')).all().all())
        for method,report in reports.items():
            regression=report['kind']=='ridge'
            self.assertEqual(metric_values(predictions.DMS_score,predictions[method],regression),report['oof_metrics'])
            fold_spearman=[r['metrics']['spearman'] for r in report['folds']]
            self.assertEqual(report['fold_summary']['spearman']['mean'],np.mean(fold_spearman))
            self.assertEqual(report['fold_summary']['spearman']['std'],np.std(fold_spearman,ddof=1))
            self.assertNotIn('pearson',str(report).lower())
            if not regression:self.assertEqual(set(report['oof_metrics']),{'spearman'})

    def _build_synthetic_bundle(self, tmp: Path, assay_id: str, reference: str, score_scale: float = 1.0):
        folds = pd.DataFrame([
            dict(
                mutant=f'{aa}{p + 1}{alt}',
                position=p + 1,
                wt_aa=aa,
                mut_aa=alt,
                fold=p % 5,
                DMS_score=(float(p) + j / 5) * score_scale,
            )
            for p, aa in enumerate(reference)
            for j, alt in enumerate('MN')
        ])
        raw_df = pd.DataFrame({
            'mutant': folds['mutant'],
            'mutated_sequence': [reference[:r.position - 1] + r.mut_aa + reference[r.position:] for r in folds.itertuples()],
            'DMS_score': folds['DMS_score'],
        })
        raw_csv = tmp / f'{assay_id}.csv'
        raw_df.to_csv(raw_csv, index=False, lineterminator='\n')
        archive = tmp / f'{assay_id}.zip'
        member = f'DMS_ProteinGym_substitutions/{assay_id}.csv'
        with zipfile.ZipFile(archive, 'w') as zf:
            zf.write(raw_csv, member)
        data_dir = tmp / f'data_{assay_id}'
        prepare_data(data_dir, archive=archive, assay_id=assay_id, derive_metadata=True)
        return folds, raw_df, archive, member, data_dir

    def test_load_inputs_non_tem1_assay_end_to_end(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            assay_id = 'SYNTH_OTHER_2025'
            folds, raw_df, archive, member, data_dir = self._build_synthetic_bundle(tmp, assay_id, self.reference)
            folds_path = tmp / 'folds.csv'
            folds.to_csv(folds_path, index=False, lineterminator='\n')

            rng = np.random.default_rng(7)
            features = folds[['mutant', 'position', 'fold']].copy()
            features['zeroshot'] = np.linspace(-1.0, 1.0, len(folds))
            for column in VECTOR_COLUMNS:
                features[column] = list(rng.normal(size=(len(folds), 4)).astype(np.float16))
            features_path = tmp / 'features.parquet'
            features.to_parquet(features_path, index=False)

            wt_hidden = rng.normal(size=(len(self.reference), 4)).astype(np.float16)
            wt_logits = np.zeros((len(self.reference), 33), dtype=np.float16)
            aa_ids = {aa: i + 4 for i, aa in enumerate('LAGVSERTIDPKQNFYMHWC')}
            for row, z in zip(folds.itertuples(), features['zeroshot']):
                wt_logits[row.position - 1, aa_ids[row.mut_aa]] = np.float16(z)
            wt_path = tmp / 'wt.npz'
            np.savez(wt_path, wt_hidden=wt_hidden, wt_logits=wt_logits, checkpoint_name=np.array(CHECKPOINT))

            masked_dir = tmp / 'masked'
            masked_dir.mkdir()
            masked_df = folds[['mutant', 'position']].copy()
            masked_df['wild_type'] = folds['wt_aa']
            masked_df['alternate'] = folds['mut_aa']
            masked_df['DMS_score'] = folds['DMS_score']
            masked_df['esm2_score'] = folds['DMS_score'] * 2.0 + 0.1
            masked_df.to_csv(masked_dir / 'predictions.csv', index=False, lineterminator='\n')

            rho = metric_values(masked_df['DMS_score'], masked_df['esm2_score'])['spearman']
            (masked_dir / 'metrics.json').write_text(json.dumps({
                'assay_id': assay_id,
                'scope': 'full_assay',
                'n_variants': len(folds),
                'full_assay_n': len(folds),
                'score_column': 'esm2_score',
                'spearman_rho': rho,
            }))
            (masked_dir / 'run.json').write_text(json.dumps({
                'status': 'complete',
                'model': {
                    'model_id': CHECKPOINT,
                    'resolved_revision': REVISION,
                    'scoring_method': 'masked_marginals',
                },
                'performance': {},
            }))
            for fname in ('assay_metadata.json', 'inspection.json'):
                (masked_dir / fname).write_text((data_dir / fname).read_text())
            raw_bytes = archive.read_bytes()
            with zipfile.ZipFile(archive) as zf:
                member_sha = hashlib.sha256(zf.read(member)).hexdigest()
            (masked_dir / 'input_manifest.json').write_text(json.dumps({'sha256': {f'{assay_id}.csv': member_sha}}))

            paths = InputPaths(
                features=features_path,
                folds=folds_path,
                wt=wt_path,
                archive=archive,
                masked_dir=masked_dir,
            )
            data = load_inputs(paths, assay_id=assay_id, raw_member=member)
            self.assertEqual(data.assay_id, assay_id)
            self.assertEqual(len(data.rows), len(folds))
            self.assertEqual(data.validation['n_positions'], len(self.reference))
            self.assertIsNone(data.validation["embedding_revision"])
            paths.feature_manifest.write_text(json.dumps({"checkpoint": CHECKPOINT, "revision": REVISION}))
            self.assertIn(paths.feature_manifest, paths.files())
            self.assertEqual(load_inputs(paths).validation["embedding_revision"], REVISION)
            paths.feature_manifest.write_text(json.dumps({"checkpoint": CHECKPOINT, "revision": "different"}))
            with self.assertRaisesRegex(ValueError, "revision"):
                load_inputs(paths)

    def test_reuse_scores_validates_target_sequence_and_produces_compatible_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            _, _, _, _, data_a = self._build_synthetic_bundle(tmp, 'SYNTH_A_2025', self.reference, score_scale=1.0)
            folds_b, _, archive_b, member_b, data_b = self._build_synthetic_bundle(
                tmp, 'SYNTH_B_2025', self.reference, score_scale=-1.0
            )
            diff_ref = 'WCDEFGHIKL'  # differs at position 1 (like Giacomelli R72 vs Kotler P72)
            _, _, _, _, data_diff = self._build_synthetic_bundle(tmp, 'SYNTH_DIFF_2025', diff_ref, score_scale=1.0)

            source_dir = tmp / 'source_run'
            source_dir.mkdir()
            source_preds = pd.DataFrame([
                {
                    'mutant': f'{aa}{p + 1}{alt}',
                    'position': p + 1,
                    'wild_type': aa,
                    'alternate': alt,
                    'DMS_score': float(p) + j / 5,
                    'esm2_score': float(p) - j * 0.3,
                }
                for p, aa in enumerate(self.reference)
                for j, alt in enumerate('MN')
            ])
            source_preds.to_csv(source_dir / 'predictions.csv', index=False, lineterminator='\n')
            (source_dir / 'assay_metadata.json').write_text((data_a / 'assay_metadata.json').read_text())
            (source_dir / 'metrics.json').write_text(json.dumps({
                'assay_id': 'SYNTH_A_2025',
                'scope': 'full_assay',
                'full_assay_n': len(source_preds),
                'score_column': 'esm2_score',
                'spearman_rho': metric_values(source_preds['DMS_score'], source_preds['esm2_score'])['spearman'],
            }))
            (source_dir / 'run.json').write_text(json.dumps({
                'status': 'complete',
                'model': {
                    'model_id': CHECKPOINT,
                    'resolved_revision': REVISION,
                    'scoring_method': 'masked_marginals',
                },
                'performance': {'device': 'cpu'},
            }))

            reused_b = tmp / 'reused_b'
            with patch.object(
                cli.sys,
                'argv',
                ['bioscience-plm', 'reuse-scores', '--data-dir', str(data_b), '--source', str(source_dir), '--output', str(reused_b)],
            ):
                cli.main()

            reused_b_2 = tmp / 'reused_b_2'
            with patch.object(
                cli.sys,
                'argv',
                ['bioscience-plm', 'reuse-scores', '--data-dir', str(data_b), '--source', str(source_dir), '--output', str(reused_b_2)],
            ):
                cli.main()

            comp = compare([reused_b, reused_b_2], replicates=10, seed=0)
            self.assertEqual(comp['assay_id'], 'SYNTH_B_2025')
            self.assertEqual(comp['runs'][1]['delta_ci95'], [0.0, 0.0])

            # Verify compatibility with supervised.load_inputs
            folds_b.to_csv(tmp / 'folds_b.csv', index=False, lineterminator='\n')
            rng = np.random.default_rng(11)
            features_b = folds_b[['mutant', 'position', 'fold']].copy()
            features_b['zeroshot'] = np.linspace(-1.0, 1.0, len(folds_b))
            for column in VECTOR_COLUMNS:
                features_b[column] = list(rng.normal(size=(len(folds_b), 4)).astype(np.float16))
            features_b.to_parquet(tmp / 'features_b.parquet', index=False)
            wt_hidden = rng.normal(size=(len(self.reference), 4)).astype(np.float16)
            wt_logits = np.zeros((len(self.reference), 33), dtype=np.float16)
            aa_ids = {aa: i + 4 for i, aa in enumerate('LAGVSERTIDPKQNFYMHWC')}
            for row, z in zip(folds_b.itertuples(), features_b['zeroshot']):
                wt_logits[row.position - 1, aa_ids[row.mut_aa]] = np.float16(z)
            np.savez(tmp / 'wt_b.npz', wt_hidden=wt_hidden, wt_logits=wt_logits, checkpoint_name=np.array(CHECKPOINT))

            loaded = load_inputs(
                InputPaths(
                    features=tmp / 'features_b.parquet',
                    folds=tmp / 'folds_b.csv',
                    wt=tmp / 'wt_b.npz',
                    archive=archive_b,
                    masked_dir=reused_b,
                ),
                assay_id='SYNTH_B_2025',
                raw_member=member_b,
            )
            self.assertEqual(loaded.assay_id, 'SYNTH_B_2025')

            # Reject reuse when target_seq differs at even a single residue.
            with patch.object(
                cli.sys,
                'argv',
                [
                    'bioscience-plm',
                    'reuse-scores',
                    '--data-dir',
                    str(data_diff),
                    '--source',
                    str(source_dir),
                    '--output',
                    str(tmp / 'reused_diff'),
                ],
            ), self.assertRaisesRegex(SystemExit, 'target_seq differs'):
                cli.main()

    def test_windowed_wt_and_masked_window_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            full_ref = 'ACDEFGHIKLMNPQ'  # len 14
            win_start, win_end = 3, 12   # window len 10 -> positions 4..10 inside
            assay_id = 'SYNTH_WIN_2025'
            folds = pd.DataFrame([
                dict(
                    mutant=f'{full_ref[p - 1]}{p}{alt}',
                    position=p,
                    wt_aa=full_ref[p - 1],
                    mut_aa=alt,
                    fold=(p - 4) % 5,
                    DMS_score=float(p) + j / 5,
                )
                for p in range(4, 11)
                for j, alt in enumerate('WY')
            ])
            raw_df = pd.DataFrame({
                'mutant': folds['mutant'],
                'mutated_sequence': [full_ref[:r.position - 1] + r.mut_aa + full_ref[r.position:] for r in folds.itertuples()],
                'DMS_score': folds['DMS_score'],
            })
            raw_csv = tmp / f'{assay_id}.csv'
            raw_df.to_csv(raw_csv, index=False, lineterminator='\n')
            archive = tmp / f'{assay_id}.zip'
            member = f'DMS_ProteinGym_substitutions/{assay_id}.csv'
            with zipfile.ZipFile(archive, 'w') as zf:
                zf.write(raw_csv, member)
            data_dir = tmp / f'data_{assay_id}'
            prepare_data(data_dir, archive=archive, assay_id=assay_id, derive_metadata=True)
            folds_path = tmp / 'folds.csv'
            folds.to_csv(folds_path, index=False, lineterminator='\n')

            rng = np.random.default_rng(19)
            features = folds[['mutant', 'position', 'fold']].copy()
            features['zeroshot'] = np.linspace(-1.0, 1.0, len(folds))
            for column in VECTOR_COLUMNS:
                features[column] = list(rng.normal(size=(len(folds), 4)).astype(np.float16))
            features.to_parquet(tmp / 'features.parquet', index=False)

            wt_len = win_end - win_start + 1
            wt_hidden = rng.normal(size=(wt_len, 4)).astype(np.float16)
            wt_logits = np.zeros((wt_len, 33), dtype=np.float16)
            aa_ids = {aa: i + 4 for i, aa in enumerate('LAGVSERTIDPKQNFYMHWC')}
            for row, z in zip(folds.itertuples(), features['zeroshot']):
                wt_logits[row.position - win_start, aa_ids[row.mut_aa]] = np.float16(z)
            np.savez(
                tmp / 'wt.npz',
                wt_hidden=wt_hidden,
                wt_logits=wt_logits,
                checkpoint_name=np.array(CHECKPOINT),
                window_start=np.int64(win_start),
                window_end=np.int64(win_end),
                full_reference_length=np.int64(len(full_ref)),
            )

            masked_dir = tmp / 'masked'
            masked_dir.mkdir()
            masked_df = folds[['mutant', 'position']].copy()
            masked_df['wild_type'] = folds['wt_aa']
            masked_df['alternate'] = folds['mut_aa']
            masked_df['DMS_score'] = folds['DMS_score']
            masked_df['esm2_score'] = folds['DMS_score'] * 1.5
            masked_df.to_csv(masked_dir / 'predictions.csv', index=False, lineterminator='\n')
            rho = metric_values(masked_df['DMS_score'], masked_df['esm2_score'])['spearman']
            (masked_dir / 'metrics.json').write_text(json.dumps({
                'assay_id': assay_id, 'scope': 'full_assay', 'n_variants': len(folds),
                'full_assay_n': len(folds), 'score_column': 'esm2_score', 'spearman_rho': rho,
            }))
            (masked_dir / 'run.json').write_text(json.dumps({
                'status': 'complete',
                'model': {'model_id': CHECKPOINT, 'resolved_revision': REVISION, 'scoring_method': 'masked_marginals'},
                'performance': {'sequence_window': {'start': win_start, 'end': win_end, 'length': wt_len, 'full_length': len(full_ref)}},
            }))
            for fname in ('assay_metadata.json', 'inspection.json'):
                (masked_dir / fname).write_text((data_dir / fname).read_text())
            with zipfile.ZipFile(archive) as zf:
                member_sha = hashlib.sha256(zf.read(member)).hexdigest()
            (masked_dir / 'input_manifest.json').write_text(json.dumps({'sha256': {f'{assay_id}.csv': member_sha}}))

            paths = InputPaths(tmp / 'features.parquet', folds_path, tmp / 'wt.npz', archive, masked_dir)
            loaded = load_inputs(paths, assay_id=assay_id, raw_member=member)
            self.assertEqual(loaded.window_start, win_start)
            self.assertEqual(loaded.validation['sequence_window']['start'], win_start)
            expected_delta = loaded.matrices['emb_mut_pos'] - loaded.wt_hidden[loaded.rows['position'].to_numpy() - win_start]
            np.testing.assert_array_equal(loaded.representation('emb_mut_pos_delta')[:, 4:], expected_delta)

            # Mismatched window between zero-shot masked run and WT embeddings is rejected.
            bad_run = json.loads((masked_dir / 'run.json').read_text())
            bad_run['performance']['sequence_window']['start'] = 1
            bad_run['performance']['sequence_window']['end'] = 10
            (masked_dir / 'run.json').write_text(json.dumps(bad_run))
            with self.assertRaisesRegex(ValueError, 'WT window'):
                load_inputs(paths, assay_id=assay_id, raw_member=member)
