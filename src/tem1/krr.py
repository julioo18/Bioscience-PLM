"""CPU-only nested RBF Kernel Ridge benchmark on frozen TEM-1 features and position folds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import spearmanr
from sklearn.kernel_ridge import KernelRidge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_info, threadpool_limits

from .data import ASSAY_ID, sha256, write_json
from .supervised import (
    CHECKPOINT,
    REPRESENTATIONS,
    REVISION,
    ZERO_SHOT,
    InputPaths,
    align_table,
    finite_values,
    load_inputs,
    load_results,
    metric_values,
    result_table,
    same_values,
    summarize,
)

KRR_ALPHA_GRID = 10.0 ** np.arange(-3.0, 2.5, 0.5)
KRR_GAMMA_MULTIPLIERS = 10.0 ** np.arange(-2.0, 1.5, 0.5)
DEFAULT_REPRESENTATIONS = ('emb_mut_pos_delta',)
DEFAULT_OUTPUT = Path('results/supervised/krr_rbf')
DEFAULT_BASELINE_DIR = Path('results/supervised/baseline')


def _validate_positive_grid(values, name: str) -> np.ndarray:
    grid = np.asarray(values, dtype=np.float64)
    if grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all() or (grid <= 0).any():
        raise ValueError(f'{name}: require a non-empty 1D grid of finite positive values')
    return grid


def resolve_gammas(n_features: int, gamma_multipliers=KRR_GAMMA_MULTIPLIERS) -> np.ndarray:
    """Scale RBF gamma multipliers by feature width so ||x_i - x_j||^2 * gamma stays O(1)."""
    if n_features < 1:
        raise ValueError('n_features must be positive')
    multipliers = _validate_positive_grid(gamma_multipliers, 'gamma_multipliers')
    return multipliers / float(n_features)


def fit_predict_krr(X_train, y_train, X_test, alpha: float, gamma: float) -> np.ndarray:
    """Standardize features and center target strictly on training data before RBF KernelRidge."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    y_mean = float(np.mean(y_train))
    model = KernelRidge(alpha=float(alpha), kernel='rbf', gamma=float(gamma))
    model.fit(X_train_scaled, y_train - y_mean)
    return y_mean + model.predict(X_test_scaled)


def fit_outer_fold(X, y, positions, folds, k, alphas=KRR_ALPHA_GRID, gamma_multipliers=KRR_GAMMA_MULTIPLIERS):
    """Select (alpha, gamma) via inner GroupKFold(4) and refit KernelRidge on outer training positions."""
    alphas = _validate_positive_grid(alphas, 'alphas')
    multipliers = _validate_positive_grid(gamma_multipliers, 'gamma_multipliers')
    gammas = resolve_gammas(X.shape[1], multipliers)

    test = folds == k
    train = ~test
    if set(positions[train]) & set(positions[test]) or not test.any():
        raise ValueError('outer split leaks positions or has no test rows')

    X_train, y_train, pos_train = X[train], y[train], positions[train]
    inner = list(GroupKFold(4).split(X_train, y_train, groups=pos_train))
    audit = []
    mse_sum = np.zeros((len(gammas), len(alphas)), dtype=np.float64)

    for fit_idx, val_idx in inner:
        train_pos, val_pos = pos_train[fit_idx], pos_train[val_idx]
        if set(train_pos) & set(val_pos):
            raise ValueError('inner split leaks positions')
        audit.append(dict(
            n_train=len(fit_idx),
            n_validation=len(val_idx),
            n_train_positions=len(set(train_pos)),
            n_validation_positions=len(set(val_pos)),
        ))

        scaler = StandardScaler()
        X_fit = scaler.fit_transform(X_train[fit_idx])
        X_val = scaler.transform(X_train[val_idx])
        y_fit = y_train[fit_idx]
        y_val = y_train[val_idx]
        y_mean = float(np.mean(y_fit))
        y_centered = y_fit - y_mean

        d2_fit = np.maximum(euclidean_distances(X_fit, X_fit, squared=True), 0.0)
        d2_fit = 0.5 * (d2_fit + d2_fit.T)
        d2_val = np.maximum(euclidean_distances(X_val, X_fit, squared=True), 0.0)

        for gi, gamma in enumerate(gammas):
            K_fit = np.exp(-gamma * d2_fit)
            K_val = np.exp(-gamma * d2_val)
            # Spectral decomposition solves all alphas for a fixed (split, gamma) in one pass.
            eigvals, eigvecs = linalg.eigh(K_fit, overwrite_a=True, check_finite=False)
            eigvals = np.maximum(eigvals, 0.0)
            q_t_y = eigvecs.T @ y_centered
            K_val_q = K_val @ eigvecs
            preds = y_mean + K_val_q @ (q_t_y[:, None] / (eigvals[:, None] + alphas[None, :]))
            mse_sum[gi] += np.mean((preds - y_val[:, None]) ** 2, axis=0)

    mean_mse = mse_sum / len(inner)
    best_gi, best_ai = np.unravel_index(int(np.argmin(mean_mse)), mean_mse.shape)
    best_alpha = float(alphas[best_ai])
    best_gamma = float(gammas[best_gi])
    best_multiplier = float(multipliers[best_gi])
    alpha_on_boundary = bool(best_ai == 0 or best_ai == len(alphas) - 1)
    gamma_on_boundary = bool(best_gi == 0 or best_gi == len(gammas) - 1)

    predicted = fit_predict_krr(X_train, y_train, X[test], best_alpha, best_gamma)
    inner_mse_by_params = [
        dict(
            alpha=float(a),
            gamma=float(g),
            gamma_multiplier=float(m),
            mean_mse=float(mean_mse[gi, ai]),
        )
        for gi, (g, m) in enumerate(zip(gammas, multipliers))
        for ai, a in enumerate(alphas)
    ]

    report = dict(
        fold=k,
        alpha=best_alpha,
        gamma=best_gamma,
        gamma_multiplier=best_multiplier,
        alpha_on_boundary=alpha_on_boundary,
        gamma_on_boundary=gamma_on_boundary,
        selected_inner_mse=float(mean_mse[best_gi, best_ai]),
        n_train=int(train.sum()),
        n_test=int(test.sum()),
        n_train_positions=len(set(pos_train)),
        n_test_positions=len(set(positions[test])),
        inner_splits=audit,
        inner_mse_by_params=inner_mse_by_params,
        metrics=metric_values(y[test], predicted, True),
    )
    return test, predicted, report


def paired_position_bootstrap(y, positions, pred_model, pred_baseline, replicates: int = 2000, seed: int = 0) -> dict:
    """Compute paired position-cluster bootstrap intervals for model minus baseline."""
    if replicates < 1:
        raise ValueError('replicates must be positive')
    y_arr = finite_values(y, 'target')
    pos_arr = finite_values(positions, 'positions')
    model_arr = finite_values(pred_model, 'pred_model')
    base_arr = finite_values(pred_baseline, 'pred_baseline')
    if not (y_arr.ndim == 1 and pos_arr.shape == y_arr.shape == model_arr.shape == base_arr.shape):
        raise ValueError('paired bootstrap arrays must be 1D and have identical shape')
    if len(y_arr) < 3:
        raise ValueError('paired bootstrap requires at least three variants')

    model_point = metric_values(y_arr, model_arr, regression=True)
    base_point = metric_values(y_arr, base_arr, regression=True)
    delta_point = {key: float(model_point[key] - base_point[key]) for key in ('spearman', 'rmse', 'mae')}

    unique_pos = np.unique(pos_arr)
    groups = [np.flatnonzero(pos_arr == p) for p in unique_pos]
    rng = np.random.default_rng(seed)

    boot_model = np.empty((replicates, 3), dtype=np.float64)
    boot_base = np.empty((replicates, 3), dtype=np.float64)
    for b in range(replicates):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        yb, mb, bb = y_arr[idx], model_arr[idx], base_arr[idx]
        boot_model[b] = (
            spearmanr(yb, mb).statistic,
            np.sqrt(mean_squared_error(yb, mb)),
            mean_absolute_error(yb, mb),
        )
        boot_base[b] = (
            spearmanr(yb, bb).statistic,
            np.sqrt(mean_squared_error(yb, bb)),
            mean_absolute_error(yb, bb),
        )

    if not np.isfinite(boot_model).all() or not np.isfinite(boot_base).all():
        raise ValueError('undefined metric in paired bootstrap replicate')

    boot_delta = boot_model - boot_base
    metric_names = ('spearman', 'rmse', 'mae')
    return dict(
        replicates=int(replicates),
        seed=int(seed),
        n_variants=int(len(y_arr)),
        n_positions=int(len(groups)),
        bootstrap_unit='position; paired across models',
        model=model_point,
        baseline=base_point,
        delta=delta_point,
        delta_ci95={
            name: np.quantile(boot_delta[:, i], [0.025, 0.975]).tolist()
            for i, name in enumerate(metric_names)
        },
        model_ci95=dict(spearman=np.quantile(boot_model[:, 0], [0.025, 0.975]).tolist()),
        baseline_ci95=dict(spearman=np.quantile(boot_base[:, 0], [0.025, 0.975]).tolist()),
    )


def _load_baseline_results(baseline_dir: Path):
    """Load saved baseline results, tolerating Windows CRLF checkout of predictions.csv."""
    try:
        preds, result = load_results(baseline_dir)
        return preds, result, 'exact'
    except ValueError:
        baseline_dir = Path(baseline_dir)
        result = json.loads((baseline_dir / 'metrics.json').read_text())
        pred_path = baseline_dir / 'predictions.csv'
        lf_sha = hashlib.sha256(pred_path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
        if result.get('status') != 'complete' or lf_sha != result.get('predictions_sha256'):
            raise
        preds = pd.read_csv(pred_path)
        if len(preds) != result['validation']['n_variants'] or preds['mutant'].duplicated().any():
            raise ValueError('saved OOF variant count/uniqueness mismatch')
        return preds, result, 'lf_normalized_crlf'


def compare_with_baseline(
    predictions: pd.DataFrame,
    baseline_dir: Path,
    representations,
    replicates: int = 2000,
    seed: int = 0,
) -> dict:
    """Align saved Ridge OOF predictions by mutant ID and run paired position bootstrap."""
    base_preds, base_result, checksum_mode = _load_baseline_results(baseline_dir)
    ids = predictions['mutant']
    base_aligned = align_table(base_preds, ids, 'baseline predictions')
    same_values(base_aligned['position'], predictions['position'].to_numpy(), 'baseline positions')
    same_values(base_aligned['fold'], predictions['fold'].to_numpy(), 'baseline folds')
    same_values(base_aligned['DMS_score'], predictions['DMS_score'].to_numpy(), 'baseline DMS_score', tolerance=1e-12)

    y = predictions['DMS_score'].to_numpy(dtype=np.float64)
    positions = predictions['position'].to_numpy(dtype=np.int64)
    comparisons = {}
    for name in representations:
        krr_col = f'krr_rbf_{name}'
        ridge_col = f'ridge_{name}'
        if krr_col in predictions.columns and ridge_col in base_aligned.columns:
            comparisons[name] = paired_position_bootstrap(
                y,
                positions,
                predictions[krr_col].to_numpy(dtype=np.float64),
                base_aligned[ridge_col].to_numpy(dtype=np.float64),
                replicates=replicates,
                seed=seed,
            )

    return dict(
        baseline_dir=str(baseline_dir),
        baseline_predictions_sha256=base_result['predictions_sha256'],
        baseline_checksum_mode=checksum_mode,
        replicates=int(replicates),
        seed=int(seed),
        comparisons=comparisons,
    )


def benchmark(
    data,
    representations=DEFAULT_REPRESENTATIONS,
    alphas=KRR_ALPHA_GRID,
    gamma_multipliers=KRR_GAMMA_MULTIPLIERS,
    threads: int = 2,
):
    """Run nested 5-fold position CV for RBF Kernel Ridge on frozen representations."""
    representations = tuple(representations)
    if (
        not representations
        or len(set(representations)) != len(representations)
        or set(representations) - set(REPRESENTATIONS)
    ):
        raise ValueError('choose unique, known representations')
    if threads < 1:
        raise ValueError('require positive threads')
    alphas = _validate_positive_grid(alphas, 'alphas')
    multipliers = _validate_positive_grid(gamma_multipliers, 'gamma_multipliers')

    rows = data.rows
    predictions = rows[['mutant', 'position', 'fold', 'DMS_score', *ZERO_SHOT]].copy()
    y = rows['DMS_score'].to_numpy(dtype=float)
    positions, folds = rows['position'].to_numpy(), rows['fold'].to_numpy()
    if set(folds) != set(range(5)) or not rows.groupby('position')['fold'].nunique().eq(1).all():
        raise ValueError('require five fixed position folds')

    reports = {}
    for name in ZERO_SHOT:
        z = rows[name].to_numpy()
        reports[name] = dict(
            kind='zero_shot',
            representation=None,
            n_features=0,
            **summarize(
                [dict(fold=k, n_test=int((folds == k).sum()), alpha=None, metrics=metric_values(y[folds == k], z[folds == k]))
                 for k in range(5)],
                y,
                z,
            ),
        )

    with threadpool_limits(limits=threads):
        pools = threadpool_info()
        for name in representations:
            start = time.perf_counter()
            X = data.representation(name)
            oof = np.full(len(y), np.nan)
            visits = np.zeros(len(y), dtype=int)
            fold_reports = []
            for k in range(5):
                test, pred, report = fit_outer_fold(X, y, positions, folds, k, alphas, multipliers)
                oof[test] = pred
                visits[test] += 1
                fold_reports.append(report)
                print(
                    f'krr_rbf_{name}: fold {k}, alpha={report["alpha"]:g}, '
                    f'gamma_mult={report["gamma_multiplier"]:g}, Spearman={report["metrics"]["spearman"]:.6f}',
                    flush=True,
                )
            if not (visits == 1).all() or not np.isfinite(oof).all():
                raise ValueError('every variant must receive exactly one finite OOF prediction')
            predictions['krr_rbf_' + name] = oof
            reports['krr_rbf_' + name] = dict(
                kind='krr_rbf',
                representation=name,
                n_features=X.shape[1],
                seconds=time.perf_counter() - start,
                any_alpha_on_boundary=any(r['alpha_on_boundary'] for r in fold_reports),
                any_gamma_on_boundary=any(r['gamma_on_boundary'] for r in fold_reports),
                **summarize(fold_reports, y, oof, True),
            )
    return predictions, reports, pools


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, default=InputPaths.features)
    parser.add_argument('--folds', type=Path, default=InputPaths.folds)
    parser.add_argument('--wt', type=Path, default=InputPaths.wt)
    parser.add_argument('--archive', type=Path, default=InputPaths.archive)
    parser.add_argument('--masked-dir', type=Path, default=InputPaths.masked_dir)
    parser.add_argument('--representations', nargs='+', choices=REPRESENTATIONS, default=list(DEFAULT_REPRESENTATIONS))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--compare-baseline', type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument('--no-compare-baseline', action='store_true')
    parser.add_argument('--bootstrap-replicates', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    args = parser.parse_args(argv)

    if args.output.exists() and any(args.output.iterdir()):
        parser.error('choose a new or empty output directory')
    if not args.no_compare_baseline and args.compare_baseline != DEFAULT_BASELINE_DIR and not args.compare_baseline.exists():
        parser.error(f'baseline directory not found: {args.compare_baseline}')

    paths = InputPaths(args.features, args.folds, args.wt, args.archive, args.masked_dir)
    start = time.perf_counter()
    data = load_inputs(paths)
    predictions, methods, pools = benchmark(data, args.representations, threads=args.threads)

    baseline_comparison = None
    if not args.no_compare_baseline and args.compare_baseline.exists():
        baseline_comparison = compare_with_baseline(
            predictions,
            args.compare_baseline,
            args.representations,
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed,
        )

    result = dict(
        status='complete',
        assay_id=ASSAY_ID,
        validation=data.validation,
        methods=methods,
        baseline_comparison=baseline_comparison,
        configuration=dict(
            representations=args.representations,
            alpha_grid=KRR_ALPHA_GRID.tolist(),
            gamma_multipliers=KRR_GAMMA_MULTIPLIERS.tolist(),
            gamma_rule='gamma = gamma_multiplier / n_features',
            outer_cv='fixed five position folds from CSV',
            inner_cv='GroupKFold(4), shuffle=False',
            hyperparameter_selection='minimum unweighted mean validation MSE across inner folds (exact spectral eigh)',
            preprocessing='StandardScaler on features + y_train mean centering inside every inner split; refit on outer train',
            estimator='KernelRidge(kernel=rbf)',
            compute_dtype='float64',
            stored_embedding_dtype='float16',
            n_jobs=1,
            threads=args.threads,
            device='cpu',
            summary='unweighted fold mean and sample standard deviation (ddof=1); pooled OOF separate',
            seed=None,
            randomness='deterministic GroupKFold and KernelRidge; bootstrap uses --bootstrap-seed',
            checkpoint=CHECKPOINT,
            masked_checkpoint_revision=REVISION,
            embedding_revision='not recorded in original artifacts; input bytes identified by SHA-256',
            zero_shot_methods=dict(
                zeroshot_wt='unmasked WT-marginals from Parquet',
                zeroshot_masked='masked-marginals from saved 150M predictions',
            ),
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        ),
        input_sha256={str(p): sha256(p) for p in paths.files()},
        source_sha256={
            str(p): sha256(p)
            for p in [Path(__file__), Path(__file__).with_name('supervised.py'), Path(__file__).with_name('data.py')]
        },
        environment=dict(
            python=sys.version,
            platform=platform.platform(),
            cpu=platform.processor(),
            packages={
                p: importlib.metadata.version(p)
                for p in ('numpy', 'scipy', 'scikit-learn', 'pandas', 'pyarrow', 'threadpoolctl')
            },
            threadpools=pools,
        ),
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
        seconds=time.perf_counter() - start,
        limitations=[
            'One assay and fixed five position folds; no independent protein benchmark.',
            'Fold SD is descriptive, not a confidence interval; training sets overlap.',
            'Comparing representations or models on the same outer folds makes selection exploratory.',
            'Zero-shot scores are rankings, not calibrated fitness; RMSE/MAE are reported only for regressors.',
            'Pooled OOF Spearman also compares predictions from different fitted models across folds.',
        ],
    )

    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output / 'predictions.csv', index=False, lineterminator='\n')
    result['predictions_sha256'] = sha256(args.output / 'predictions.csv')
    write_json(args.output / 'metrics.json', result)

    print(result_table(result).to_string(float_format=lambda value: f'{value:.6f}'))
    for name in args.representations:
        rep_report = methods[f'krr_rbf_{name}']
        if rep_report['any_alpha_on_boundary'] or rep_report['any_gamma_on_boundary']:
            print(
                f'WARNING: {name} hit grid boundary '
                f'(alpha={rep_report["any_alpha_on_boundary"]}, gamma={rep_report["any_gamma_on_boundary"]})',
                flush=True,
            )
    if baseline_comparison and baseline_comparison['comparisons']:
        print('\nPaired position-cluster bootstrap vs Ridge baseline (KRR - Ridge):')
        for name, comp in baseline_comparison['comparisons'].items():
            d = comp['delta']
            ci = comp['delta_ci95']
            print(
                f'  {name}: dSpearman={d["spearman"]:+.6f} [{ci["spearman"][0]:+.6f}, {ci["spearman"][1]:+.6f}], '
                f'dRMSE={d["rmse"]:+.6f} [{ci["rmse"][0]:+.6f}, {ci["rmse"][1]:+.6f}], '
                f'dMAE={d["mae"]:+.6f} [{ci["mae"][0]:+.6f}, {ci["mae"][1]:+.6f}]',
                flush=True,
            )
    print(f'Results: {args.output}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
