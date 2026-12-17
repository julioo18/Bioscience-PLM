"""Nested RBF Kernel Ridge benchmark on frozen protein features and position folds."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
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

from .studies import DEFAULT_STUDY
from .data import sha256, write_json
from .supervised import (
    CHECKPOINT,
    REPRESENTATIONS,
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
DEFAULT_OUTPUT = DEFAULT_STUDY.supervised / 'krr_rbf'
DEFAULT_BASELINE_DIR = DEFAULT_STUDY.supervised / 'baseline'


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


def _inner_eigh_mse_cuda(d2_fit, d2_val, y_centered, y_val, y_mean: float, gammas, alphas) -> np.ndarray:
    """Exact FP64 spectral inner-CV MSE evaluation on CUDA (TF32 disabled)."""
    import torch

    if not torch.cuda.is_available():
        raise ValueError('CUDA requested for KRR inner CV but unavailable; use --device cpu')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device('cuda')
    with torch.inference_mode():
        d2_fit_t = torch.as_tensor(d2_fit, dtype=torch.float64, device=device)
        d2_val_t = torch.as_tensor(d2_val, dtype=torch.float64, device=device)
        y_c_t = torch.as_tensor(y_centered, dtype=torch.float64, device=device)
        y_val_t = torch.as_tensor(y_val, dtype=torch.float64, device=device)
        alphas_t = torch.as_tensor(alphas, dtype=torch.float64, device=device)
        out = np.empty((len(gammas), len(alphas)), dtype=np.float64)
        for gi, gamma in enumerate(gammas):
            k_fit = torch.exp(-float(gamma) * d2_fit_t)
            k_val = torch.exp(-float(gamma) * d2_val_t)
            eigvals, eigvecs = torch.linalg.eigh(k_fit)
            eigvals = torch.clamp(eigvals, min=0.0)
            q_t_y = eigvecs.T @ y_c_t
            k_val_q = k_val @ eigvecs
            preds = float(y_mean) + k_val_q @ (q_t_y[:, None] / (eigvals[:, None] + alphas_t[None, :]))
            out[gi] = torch.mean((preds - y_val_t[:, None]) ** 2, dim=0).cpu().numpy()
        torch.cuda.synchronize(device)
    return out


def fit_outer_fold(
    X,
    y,
    positions,
    folds,
    k,
    alphas=KRR_ALPHA_GRID,
    gamma_multipliers=KRR_GAMMA_MULTIPLIERS,
    device: str = 'cpu',
):
    """Select (alpha, gamma) via inner GroupKFold(4) and refit KernelRidge on outer training positions."""
    if device not in ('cpu', 'cuda'):
        raise ValueError(f"Unsupported KRR device {device!r}; expected 'cpu' or 'cuda'")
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

        if device == 'cuda':
            mse_sum += _inner_eigh_mse_cuda(d2_fit, d2_val, y_centered, y_val, y_mean, gammas, alphas)
        else:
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


def compare_with_baseline(
    predictions: pd.DataFrame,
    baseline_dir: Path,
    representations,
    replicates: int = 2000,
    seed: int = 0,
) -> dict:
    """Align saved Ridge OOF predictions by mutant ID and run paired position bootstrap."""
    base_preds, base_result = load_results(baseline_dir)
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
        replicates=int(replicates),
        seed=int(seed),
        comparisons=comparisons,
    )


def resolve_baseline_dir(
    compare_baseline: Path | None,
    no_compare_baseline: bool,
    assay_id: str,
) -> Path | None:
    """Resolve optional Ridge baseline directory without pointing non-TEM-1 runs at TEM-1."""
    if no_compare_baseline:
        return None
    if compare_baseline is not None:
        if not compare_baseline.exists():
            raise ValueError(f'baseline directory not found: {compare_baseline}')
        return compare_baseline
    if assay_id == DEFAULT_STUDY.assay_id and DEFAULT_BASELINE_DIR.exists():
        return DEFAULT_BASELINE_DIR
    return None


def validate_baseline_for_data(data, baseline_dir: Path, representations) -> None:
    """Validate Ridge baseline alignment before running expensive KRR folds."""
    base_preds, base_result = load_results(baseline_dir)
    base_assay = base_result.get('assay_id')
    if base_assay is not None and base_assay != data.assay_id:
        raise ValueError(
            f'baseline assay_id {base_assay!r} differs from target assay {data.assay_id!r} ({baseline_dir})'
        )
    base_aligned = align_table(base_preds, data.rows['mutant'], 'baseline predictions')
    same_values(base_aligned['position'], data.rows['position'].to_numpy(), 'baseline positions')
    same_values(base_aligned['fold'], data.rows['fold'].to_numpy(), 'baseline folds')
    same_values(base_aligned['DMS_score'], data.rows['DMS_score'].to_numpy(), 'baseline DMS_score', tolerance=1e-12)
    available = [name for name in representations if f'ridge_{name}' in base_aligned.columns]
    if not available:
        raise ValueError(f'baseline {baseline_dir} contains none of the requested ridge representations')


def benchmark(
    data,
    representations=DEFAULT_REPRESENTATIONS,
    alphas=KRR_ALPHA_GRID,
    gamma_multipliers=KRR_GAMMA_MULTIPLIERS,
    threads: int = 2,
    device: str = 'cpu',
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
    if device not in ('cpu', 'cuda'):
        raise ValueError(f"Unsupported KRR device {device!r}; expected 'cpu' or 'cuda'")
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
                test, pred, report = fit_outer_fold(X, y, positions, folds, k, alphas, multipliers, device=device)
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
    parser.add_argument('--assay-id')
    parser.add_argument('--raw-member')
    parser.add_argument('--checkpoint', default=CHECKPOINT)
    parser.add_argument('--revision')
    parser.add_argument('--representations', nargs='+', choices=REPRESENTATIONS, default=list(DEFAULT_REPRESENTATIONS))
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu',
                        help='device for exact FP64 inner-CV spectral eigh (outer refits run on CPU)')
    parser.add_argument('--compare-baseline', type=Path, default=None,
                        help='Ridge baseline directory for paired bootstrap (defaults to TEM-1 only for TEM-1 runs)')
    parser.add_argument('--no-compare-baseline', action='store_true')
    parser.add_argument('--bootstrap-replicates', type=int, default=2000)
    parser.add_argument('--bootstrap-seed', type=int, default=0)
    args = parser.parse_args(argv)

    if args.output.exists() and any(args.output.iterdir()):
        parser.error('choose a new or empty output directory')
    if not args.no_compare_baseline and args.compare_baseline is not None and not args.compare_baseline.exists():
        parser.error(f'baseline directory not found: {args.compare_baseline}')

    paths = InputPaths(args.features, args.folds, args.wt, args.archive, args.masked_dir)
    start = time.perf_counter()
    data = load_inputs(
        paths,
        assay_id=args.assay_id,
        raw_member=args.raw_member,
        checkpoint=args.checkpoint,
        revision=args.revision,
    )
    baseline_dir = resolve_baseline_dir(args.compare_baseline, args.no_compare_baseline, data.assay_id)
    if baseline_dir is not None:
        validate_baseline_for_data(data, baseline_dir, args.representations)
    elif not args.no_compare_baseline:
        print('INFO: baseline comparison skipped (pass --compare-baseline <ridge_dir> for non-TEM-1 assays)', flush=True)

    predictions, methods, pools = benchmark(data, args.representations, threads=args.threads, device=args.device)

    baseline_comparison = None
    if baseline_dir is not None:
        baseline_comparison = compare_with_baseline(
            predictions,
            baseline_dir,
            args.representations,
            replicates=args.bootstrap_replicates,
            seed=args.bootstrap_seed,
        )

    device_desc = 'cpu' if args.device == 'cpu' else 'cuda (inner eigh float64), cpu (outer refits)'
    result = dict(
        status='complete',
        assay_id=data.assay_id,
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
            device=device_desc,
            summary='unweighted fold mean and sample standard deviation (ddof=1); pooled OOF separate',
            seed=None,
            randomness='deterministic GroupKFold and KernelRidge; bootstrap uses --bootstrap-seed',
            checkpoint=args.checkpoint,
            masked_checkpoint_revision=data.validation['masked_checkpoint_revision'],
            embedding_revision=data.validation['embedding_revision'],
            zero_shot_methods=dict(
                zeroshot_wt='unmasked WT-marginals from Parquet',
                zeroshot_masked=f'masked-marginals from saved {args.checkpoint} predictions',
            ),
            args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        ),
        input_sha256={p.as_posix(): sha256(p) for p in paths.files()},
        source_sha256={
            str(p): sha256(p)
            for p in [Path(__file__), Path(__file__).with_name('supervised.py'), Path(__file__).with_name('data.py'), Path(__file__).with_name('studies.py')]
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
