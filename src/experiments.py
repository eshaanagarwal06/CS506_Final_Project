"""Unified WER regression experiments using reference-only features.

Five-fold grouped development, feature-group comparisons, frozen final
training and independent evaluation. Smoke runs are never final runs.
"""

import argparse
import hashlib
import json
import platform
import time
import warnings
from pathlib import Path

import joblib
import sklearn
from threadpoolctl import threadpool_limits
from sklearn.exceptions import ConvergenceWarning
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import features
from features import (SEED, N_FOLDS, REQUIRED, STRUCTURE, UNIGRAMS, DIVERSITY,
                      feature_columns, prepare_dataset, make_folds, fit_features,
                      transform_features, read_dataset)


# ========== SETTINGS ==========

BASELINE_NAMES = ('mean', 'median')
MODEL_NAMES = ('ridge', 'random_forest', 'hist_gradient_boosting', 'mlp')
FEATURE_CONFIGS = (
    'text', 'text_coverage', 'phonetic', 'text_structure', 'text_unigrams',
    'text_bigrams', 'text_diversity_rarity', 'text_phonetic', 'all',
)


# ========== MODEL CONSTRUCTION ==========

def make_model(name, smoke=False, n_jobs=-1):
    """Return a fresh, unfitted estimator with fixed hyperparameters.

    Smoke models have reduced training budgets and are for code checks only.
    Scaling is part of the estimator so it is fitted on training rows only.
    """
    if name in BASELINE_NAMES:
        return DummyRegressor(strategy=name)

    if name == 'ridge':
        return make_pipeline(StandardScaler(), Ridge(alpha=10.0))

    if name == 'random_forest':
        return RandomForestRegressor(
            n_estimators=5 if smoke else 100,
            max_depth=16,
            min_samples_leaf=10,
            max_features=0.8,
            random_state=SEED,
            n_jobs=n_jobs,
        )

    if name == 'hist_gradient_boosting':
        return HistGradientBoostingRegressor(
            loss='squared_error',
            max_iter=5 if smoke else 200,
            learning_rate=0.05,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=SEED,
        )

    if name == 'mlp':
        epochs = 3 if smoke else 150
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                solver='adam',
                batch_size=64 if smoke else 1024,
                alpha=1.0,
                learning_rate_init=0.001,
                max_iter=epochs,
                early_stopping=False,
                # Patience exceeds the training budget; no internal holdout.
                n_iter_no_change=epochs + 1,
                random_state=SEED,
            ),
        )

    raise ValueError(f'Unknown model: {name}')


def select_features(X, state, config):
    """Select the ordered predictor allowlist for a fitted feature state."""
    configs = experiment_columns(state)
    if config not in configs:
        raise ValueError(f'Unknown feature configuration: {config}')
    columns = configs[config]
    if X.columns.has_duplicates or not columns:
        raise ValueError('Duplicate columns or empty feature configuration')
    missing = set(columns) - set(X.columns)
    if missing:
        raise ValueError(f'Missing predictor columns: {sorted(missing)}')
    selected = X.loc[:, columns]
    if not np.isfinite(selected.to_numpy(dtype=float)).all():
        raise ValueError('Non-finite predictor')
    return selected


# ========== PREDICTIONS AND METRICS ==========

def _finite_vector(values, name):
    """Check that values form a nonempty, finite one-dimensional array."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not values.size or not np.isfinite(values).all():
        raise ValueError(f'{name} must be a nonempty finite 1D array')
    return values


def predict_wer(model, X):
    """Predict WER, clipping negatives but retaining values above one."""
    predictions = _finite_vector(model.predict(X), 'Predictions')
    if len(predictions) != len(X):
        raise ValueError('Prediction count does not match input rows')
    return np.maximum(predictions, 0.0)


def _validate_wer_pair(actual, predicted):
    actual = _finite_vector(actual, 'Actual WER')
    predicted = _finite_vector(predicted, 'Predicted WER')
    if len(actual) != len(predicted):
        raise ValueError('Actual and predicted WER lengths differ')
    if (actual < 0).any() or (predicted < 0).any():
        raise ValueError('WER must be nonnegative')
    return actual, predicted


def regression_metrics(actual, predicted):
    """Return clip-weighted MAE, RMSE and R² in original WER units."""
    actual, predicted = _validate_wer_pair(actual, predicted)
    # R² has no meaningful denominator for a constant target or one row.
    r2 = None
    if len(actual) > 1 and not np.all(actual == actual[0]):
        r2 = float(r2_score(actual, predicted))
    return {
        'mae': float(mean_absolute_error(actual, predicted)),
        'rmse': float(np.sqrt(mean_squared_error(actual, predicted))),
        'r2': r2,
    }


def speaker_macro_mae(actual, predicted, speaker_ids):
    """Average per-speaker MAE, giving each speaker equal weight."""
    actual, predicted = _validate_wer_pair(actual, predicted)
    speakers = np.asarray(speaker_ids)
    if (speakers.ndim != 1 or len(speakers) != len(actual)
            or pd.isna(speakers).any()):
        raise ValueError('Invalid speaker IDs')
    speakers = pd.Series(speakers).astype(str)
    if speakers.str.strip().eq('').any():
        raise ValueError('Blank speaker ID')
    errors = pd.DataFrame({'speaker_id': speakers,
                           'absolute_error': np.abs(actual - predicted)})
    return float(errors.groupby('speaker_id').absolute_error.mean().mean())


# ========== EXPERIMENT DESIGN AND INPUT VALIDATION ==========

ABLATIONS = ('all_without_structure', 'all_without_unigrams',
             'all_without_bigrams', 'all_without_diversity_rarity')
BOOTSTRAPS = 5000
PERMUTATIONS = 10000
CONTROL = 'text_coverage'
FULL = 'all'
KEY = ['model', 'feature_config']


def experiment_columns(state):
    """Extend the nine Phase 2 configurations with four group removals."""
    configs = feature_columns(state)
    removed = (STRUCTURE, UNIGRAMS, [f'bi_{b}' for b in state['top_bigrams']], DIVERSITY)
    for name, group in zip(ABLATIONS, removed):
        configs[name] = [c for c in configs['all'] if c not in group]
    return configs


def core_pairs():
    return [(m, 'constant') for m in BASELINE_NAMES] + [
        (m, c) for m in MODEL_NAMES for c in FEATURE_CONFIGS]


def model_inputs(X, state, model, config):
    if model in BASELINE_NAMES:
        if config != 'constant':
            raise ValueError('Invalid baseline configuration')
        return np.zeros((len(X), 1))
    return select_features(X, state, config)


def require_disjoint(train, test):
    """Check both speaker and clip identity, not just row positions."""
    for col in ('speaker_id', 'audio_id'):
        overlap = set(train[col].astype(str)) & set(test[col].astype(str))
        if overlap:
            raise ValueError(f'Train/test {col} overlap: {len(overlap)}')


def smoke_split(frame, max_speakers=30, test_speakers=5):
    """Select whole speakers deterministically before fitting any statistics."""
    groups = sorted(frame.speaker_id.astype(str).unique())
    if max_speakers < N_FOLDS or test_speakers < 1 or len(groups) < max_speakers + test_speakers:
        raise ValueError('Not enough speakers for requested smoke development and holdout')
    chosen = np.random.default_rng(SEED).permutation(groups)
    train = frame[frame.speaker_id.astype(str).isin(chosen[:max_speakers])].copy()
    test = frame[frame.speaker_id.astype(str).isin(chosen[max_speakers:max_speakers+test_speakers])].copy()
    require_disjoint(train, test)
    return train, test


def read_frame(path):
    return pd.read_csv(path, usecols=REQUIRED, keep_default_na=False,
                       dtype={'audio_id': str, 'speaker_id': str})


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    with Path(path).open('x') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)


def read_json(path):
    with Path(path).open() as f:
        return json.load(f)


def code_environment():
    return {'python': platform.python_version(), 'numpy': np.__version__,
            'pandas': pd.__version__, 'sklearn': sklearn.__version__,
            'joblib': joblib.__version__, 'experiments_sha256': sha256(__file__),
            'features_sha256': sha256(features.__file__)}


def dataset_record(path, data, split):
    return {'path': str(Path(path).resolve()), 'sha256': sha256(path),
            'split': split, 'clips': len(data.metadata),
            'speakers': int(data.metadata.speaker_id.nunique())}


def validate_declared_path(path, split):
    # This checks the naming convention, not the provenance of the audio.
    # The collector currently does not save dataset/model provenance per row.
    name = Path(path).name
    if name not in (f'{split}_base.en_processed.csv', f'{split}_base.en_processed.csv.gz'):
        raise ValueError(f'Expected {split}_base.en_processed.csv[.gz], got {name}')


def model_parameters(smoke, n_jobs):
    result = {}
    for name in BASELINE_NAMES + MODEL_NAMES:
        model = make_model(name, smoke, n_jobs)
        if hasattr(model, 'steps'):
            result[name] = {step: est.get_params() for step, est in model.steps}
        else:
            result[name] = model.get_params()
    # Some sklearn parameters contain tuples; JSON records them as arrays.
    return result


def fit_predict(model_name, config, state, X_train, X_val, y_train, smoke, n_jobs):
    estimator = make_model(model_name, smoke, n_jobs)
    train = model_inputs(X_train, state, model_name, config)
    val = model_inputs(X_val, state, model_name, config)
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', ConvergenceWarning)
        estimator.fit(train, y_train)
    fit_seconds = time.perf_counter() - started
    last = estimator.steps[-1][1] if hasattr(estimator, 'steps') else estimator
    diagnostics = {'fit_seconds': fit_seconds, 'iterations': getattr(last, 'n_iter_', None),
                   'training_loss': getattr(last, 'loss_', None),
                   'convergence_warning': any(issubclass(w.category, ConvergenceWarning) for w in caught),
                   'warnings': ' | '.join(str(w.message) for w in caught)}
    return estimator, predict_wer(estimator, val), diagnostics


# ========== GROUPED CROSS-VALIDATION ==========


def fold_pass(data, assignments, pairs, smoke, n_jobs, state_dir, reuse=False):
    """One fresh fit per fold/configuration. Store only compact OOF arrays in RAM."""
    n = len(data.metadata)
    oof = {pair: np.full(n, np.nan) for pair in pairs}
    metrics = []
    y = data.metadata.wer.to_numpy(dtype=float)
    groups = data.metadata.speaker_id.to_numpy()
    for fold in range(N_FOLDS):
        train = np.flatnonzero(assignments.fold.to_numpy() != fold)
        val = np.flatnonzero(assignments.fold.to_numpy() == fold)
        require_disjoint(data.metadata.iloc[train], data.metadata.iloc[val])
        state_path = state_dir / f'fold_{fold}_state.json'
        state = read_json(state_path) if reuse else fit_features(data, train)
        if not reuse:
            write_json(state_path, state)
        X_train = transform_features(data, train, state)
        X_val = transform_features(data, val, state)
        if not X_train.columns.equals(X_val.columns):
            raise RuntimeError('Training/validation schema mismatch')
        print(f"{'Ablation' if reuse else 'CV'} fold {fold+1}/{N_FOLDS}: "
              f'{len(train):,} train, {len(val):,} validation clips, {len(pairs)} fits', flush=True)
        for model, config in pairs:
            _, pred, diag = fit_predict(model, config, state, X_train, X_val,
                                        y[train], smoke, n_jobs)
            if np.isfinite(oof[(model, config)][val]).any():
                raise RuntimeError('Duplicate out-of-fold predictions')
            oof[(model, config)][val] = pred
            metrics.append({'model': model, 'feature_config': config, 'fold': fold,
                            'n_train': len(train), 'n_val': len(val),
                            'train_speakers': len(set(groups[train])),
                            'val_speakers': len(set(groups[val])),
                            'n_features': 0 if model in BASELINE_NAMES else len(experiment_columns(state)[config]),
                            **regression_metrics(y[val], pred),
                            'speaker_macro_mae': speaker_macro_mae(y[val], pred, groups[val]), **diag})
    for pair, pred in oof.items():
        if not np.isfinite(pred).all():
            raise RuntimeError(f'Missing OOF predictions: {pair}')
    return oof, pd.DataFrame(metrics)


def summarize(metadata, predictions, fold_metrics=None):
    rows = []
    y = metadata.wer.to_numpy(dtype=float)
    for (model, config), pred in predictions.items():
        row = {'model': model, 'feature_config': config,
               'n_clips': len(y), 'n_speakers': metadata.speaker_id.nunique(),
               **regression_metrics(y, pred),
               'speaker_macro_mae': speaker_macro_mae(y, pred, metadata.speaker_id)}
        if fold_metrics is not None:
            f = fold_metrics[(fold_metrics.model == model) & (fold_metrics.feature_config == config)]
            for metric in ('mae', 'rmse', 'r2'):
                row[f'fold_{metric}_mean'] = f[metric].mean()
                row[f'fold_{metric}_sd'] = f[metric].std(ddof=1)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(['mae', *KEY]).reset_index(drop=True)


def select_models(summary):
    """Choose using core development scores only; deterministic tie-breaking."""
    core = summary.set_index(KEY).mae
    if not core.index.is_unique:
        raise ValueError('Duplicate model/configuration scores')
    scores = {p: float(core.loc[p]) for p in core_pairs()}
    if not np.isfinite(list(scores.values())).all():
        raise ValueError('Invalid development scores')
    best = min((p for p in scores if p[0] in MODEL_NAMES), key=lambda p: (scores[p], p))
    family_scores = {m: (scores[(m, CONTROL)] + scores[(m, FULL)])/2 for m in MODEL_NAMES}
    family = min(family_scores, key=lambda m: (family_scores[m], m))
    candidates = [(m, 'constant') for m in BASELINE_NAMES] + [
        (family, 'text'), (family, CONTROL), (family, FULL), best]
    return {'primary_family': family, 'family_scores': family_scores,
            'best_predictive_model': list(best),
            'best_predictive_cv_mae': scores[best],
            'final_pairs': [list(p) for p in dict.fromkeys(candidates)]}


def prediction_frame(metadata, pair, pred, folds=None):
    frame = metadata[['audio_id', 'speaker_id']].copy()
    frame['fold'] = -1 if folds is None else np.asarray(folds)
    frame['model'], frame['feature_config'] = pair
    frame['actual_wer'] = metadata.wer.to_numpy(dtype=float)
    frame['predicted_wer'] = pred
    frame['absolute_error'] = np.abs(frame.actual_wer - frame.predicted_wer)
    return frame


def save_predictions(directory, prefix, metadata, predictions, folds=None):
    """Write one configuration at a time to avoid huge long-form dataframes."""
    speaker_tables = []
    path = directory / f'{prefix}_predictions.csv.gz'
    for i, (pair, pred) in enumerate(predictions.items()):
        frame = prediction_frame(metadata, pair, pred, folds)
        frame.to_csv(path, mode='x' if i == 0 else 'a', header=i == 0, index=False,
                     compression='gzip')
        frame['squared_error'] = frame.absolute_error ** 2
        groups = frame.groupby('speaker_id', sort=True).agg(
            n_clips=('audio_id', 'size'), mae=('absolute_error', 'mean'),
            mse=('squared_error', 'mean')).reset_index()
        groups['rmse'] = np.sqrt(groups.pop('mse'))
        groups['model'], groups['feature_config'] = pair
        speaker_tables.append(groups)
    pd.concat(speaker_tables, ignore_index=True).to_csv(
        directory / f'{prefix}_speaker_metrics.csv', index=False, mode='x')


# ========== PAIRED SPEAKER-LEVEL COMPARISONS ==========


def paired_speaker_errors(control, extended):
    """Align predictions by clip identity; reject nonmatching targets/folds."""
    cols = ['audio_id', 'speaker_id', 'actual_wer', 'predicted_wer', 'fold']
    merged = control[cols].merge(extended[cols], on='audio_id', how='outer',
                                 suffixes=('_c', '_e'), validate='one_to_one', indicator=True)
    if not merged._merge.eq('both').all():
        raise ValueError('Paired clip IDs differ')
    for col in ('speaker_id', 'actual_wer', 'fold'):
        if not merged[f'{col}_c'].eq(merged[f'{col}_e']).all():
            raise ValueError(f'Paired {col} differs')
    y, c = _validate_wer_pair(merged.actual_wer_c, merged.predicted_wer_c)
    _, e = _validate_wer_pair(y, merged.predicted_wer_e)
    frame = pd.DataFrame({'speaker_id': merged.speaker_id_c,
                          'control_error': np.abs(y-c), 'extended_error': np.abs(y-e)})
    return frame.groupby('speaker_id', sort=True).agg(
        n_clips=('control_error', 'size'), control_sum=('control_error', 'sum'),
        extended_sum=('extended_error', 'sum')).reset_index()


def paired_statistics(control, extended, n_boot=BOOTSTRAPS, n_perm=0, seed=SEED):
    """Cluster bootstrap, plus optional two-sided speaker sign-flip test.

    Positive delta means the extended model reduces MAE. Sign flipping assumes
    independent speakers and symmetry/exchangeability under the null.
    """
    groups = paired_speaker_errors(control, extended)
    n = groups.n_clips.to_numpy(dtype=float)
    c = groups.control_sum.to_numpy(dtype=float)
    d = c - groups.extended_sum.to_numpy(dtype=float)
    delta = d.sum()/n.sum()
    macro = (d/n).mean()
    result = {'n_speakers': len(n), 'n_clips': int(n.sum()),
              'control_mae': float(c.sum()/n.sum()),
              'extended_mae': float((c-d).sum()/n.sum()),
              'delta_mae': float(delta), 'delta_speaker_macro_mae': float(macro),
              'relative_mae_improvement': float(d.sum()/c.sum()) if c.sum() else None,
              'bootstrap_repetitions': n_boot, 'permutation_repetitions': n_perm,
              'delta_ci_low': None, 'delta_ci_high': None,
              'macro_ci_low': None, 'macro_ci_high': None, 'p_value': None}
    if n_boot < 1 or n_perm < 0:
        raise ValueError('Invalid resampling budget')
    if len(n) < 2:
        return result
    rng = np.random.default_rng(seed)
    boot, macro_boot = [], []
    for start in range(0, n_boot, 128):
        ids = rng.integers(0, len(n), size=(min(128, n_boot-start), len(n)))
        boot.extend(d[ids].sum(axis=1)/n[ids].sum(axis=1))
        macro_boot.extend((d/n)[ids].mean(axis=1))
    result['delta_ci_low'], result['delta_ci_high'] = map(float, np.quantile(boot, [.025, .975]))
    result['macro_ci_low'], result['macro_ci_high'] = map(float, np.quantile(macro_boot, [.025, .975]))
    if n_perm:
        extreme = 0
        for start in range(0, n_perm, 128):
            signs = rng.integers(0, 2, size=(min(128, n_perm-start), len(n)))*2-1
            perm = (signs*d).sum(axis=1)/n.sum()
            extreme += int((np.abs(perm) >= abs(delta)-1e-15).sum())
        result['p_value'] = (extreme+1)/(n_perm+1)
    return result


def comparison_specs(family, development):
    """Only the frozen-family control/full test is confirmatory."""
    specs = []
    for m in MODEL_NAMES if development else [family]:
        specs.append(('phonetic_increment', (m, CONTROL), (m, FULL)))
        if development:
            specs += [('text_vs_median', ('median', 'constant'), (m, 'text')),
                      ('dictionary_coverage', (m, 'text'), (m, CONTROL)),
                      ('phonetic_vs_text', (m, 'text'), (m, 'phonetic')),
                      ('phonetics_without_coverage', (m, 'text'), (m, 'text_phonetic')),
                      ('coverage_with_phonetics', (m, 'text_phonetic'), (m, FULL))]
            specs += [('add_group', (m, CONTROL), (m, c)) for c in
                      ('text_structure', 'text_unigrams', 'text_bigrams', 'text_diversity_rarity')]
    if development:
        specs += [('remove_group', (family, c), (family, FULL)) for c in ABLATIONS]
    else:
        specs += [('text_vs_median', ('median', 'constant'), (family, 'text')),
                  ('dictionary_coverage', (family, 'text'), (family, CONTROL)),
                  ('full_vs_median', ('median', 'constant'), (family, FULL))]
    return specs


def compare_predictions(metadata, predictions, family, development, smoke, folds=None):
    rows = []
    for label, control, extended in comparison_specs(family, development):
        # CV comparisons are descriptive: overlapping training sets invalidate
        # a simple confirmatory independent-speaker test of the learning procedure.
        primary = not development and label == 'phonetic_increment'
        stats = paired_statistics(prediction_frame(metadata, control, predictions[control], folds),
                                  prediction_frame(metadata, extended, predictions[extended], folds),
                                  n_boot=100 if smoke else BOOTSTRAPS,
                                  n_perm=(200 if smoke else PERMUTATIONS) if primary else 0)
        rows.append({'comparison': label, 'control_model': control[0], 'control_config': control[1],
                     'extended_model': extended[0], 'extended_config': extended[1],
                     'status': 'smoke_only' if smoke else ('primary_independent' if primary else ('exploratory_oof' if development else 'exploratory_independent')),
                     **stats})
    return pd.DataFrame(rows)


# ========== DEVELOPMENT AND FROZEN FINAL MODELS ==========


def run_development(data, source, directory, smoke=False, n_jobs=1, threads=1, holdout=None):
    """Create a new run. Selection manifest is written only on success."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    if smoke != (holdout is not None):
        raise ValueError('Only smoke development receives a reserved holdout')
    run = {'schema_version': 1, 'smoke': smoke, 'seed': SEED, 'folds': N_FOLDS,
           'primary_metric': 'mae', 'selection_rule': 'minimum average control/full OOF MAE',
           'n_jobs': n_jobs, 'threads': threads, 'environment': code_environment(),
           'training_data': dataset_record(source, data, 'preliminary_subset' if smoke else 'train-other-500'),
           'model_parameters': model_parameters(smoke, n_jobs),
           'feature_configs': list(FEATURE_CONFIGS), 'ablation_configs': list(ABLATIONS),
           'bootstrap_repetitions': 100 if smoke else BOOTSTRAPS,
           'test_permutation_repetitions': 200 if smoke else PERMUTATIONS,
           'cv_intervals': 'exploratory, conditional on OOF predictions; not training variability'}
    if smoke:
        require_disjoint(data.metadata, holdout.metadata)
        run['smoke_holdout'] = dataset_record(source, holdout, 'preliminary_holdout')
        holdout.metadata[['audio_id','speaker_id']].to_csv(directory/'smoke_holdout_ids.csv', index=False)
    write_json(directory/'run_config.json', run)
    assignments = make_folds(data)
    assignments.to_csv(directory/'fold_assignments.csv', index=False)
    assignments[['speaker_id', 'fold']].drop_duplicates().to_csv(directory/'speaker_folds.csv', index=False)
    state_dir = directory/'feature_states'
    state_dir.mkdir()
    predictions, metrics = fold_pass(data, assignments, core_pairs(), smoke, n_jobs, state_dir)
    selection = select_models(summarize(data.metadata, predictions, metrics))
    family = selection['primary_family']
    extra, extra_metrics = fold_pass(data, assignments, [(family, c) for c in ABLATIONS],
                                     smoke, n_jobs, state_dir, reuse=True)
    predictions.update(extra)
    metrics = pd.DataFrame(metrics.to_dict('records') + extra_metrics.to_dict('records'))
    summary = summarize(data.metadata, predictions, metrics)
    summary['stage'] = np.where(summary.feature_config.isin(ABLATIONS), 'ablation', 'core')
    summary['core_rank'] = summary.mae.where(summary.stage.eq('core')).rank(method='min')
    metrics.to_csv(directory/'cv_fold_metrics.csv', index=False)
    summary.to_csv(directory/'cv_summary.csv', index=False)
    save_predictions(directory, 'cv', data.metadata, predictions, assignments.fold)
    comparisons = compare_predictions(data.metadata, predictions, family, True, smoke, assignments.fold)
    comparisons.to_csv(directory/'cv_comparisons.csv', index=False)
    comparisons[comparisons.comparison.isin(['add_group', 'remove_group'])].to_csv(directory/'ablation_summary.csv', index=False)
    write_json(directory/'feature_groups.json', {
        str(f): experiment_columns(read_json(state_dir/f'fold_{f}_state.json')) for f in range(N_FOLDS)})
    write_json(directory/'selected_models.json', {**selection, 'smoke': smoke,
               'run_config_sha256': sha256(directory/'run_config.json'),
               'cv_summary_sha256': sha256(directory/'cv_summary.csv')})
    print(f'Development complete: {len(metrics)} fits; {len(predictions)} configurations.\nArtifacts: {directory}', flush=True)
    return selection


def load_selection(directory, smoke=False):
    run = read_json(directory/'run_config.json')
    selected = read_json(directory/'selected_models.json')
    if run['smoke'] != smoke or selected['smoke'] != smoke:
        raise ValueError('Smoke runs cannot be used for production fitting or evaluation')
    if run['environment'] != code_environment():
        raise ValueError('Code or dependency versions changed since development; use a new run')
    if (selected['run_config_sha256'] != sha256(directory/'run_config.json') or
            selected['cv_summary_sha256'] != sha256(directory/'cv_summary.csv')):
        raise ValueError('Development artifact hash mismatch')
    expected = select_models(pd.read_csv(directory/'cv_summary.csv', float_precision='round_trip'))
    for key in ('primary_family', 'best_predictive_model', 'final_pairs'):
        if expected[key] != selected[key]:
            raise ValueError('Frozen selection differs from development metrics')
    return run, selected


def begin_stage(directory, stage):
    # Exclusive marker prevents accidental overwrite, including partial runs.
    with (directory/f'{stage}_started.json').open('x') as f:
        json.dump({'stage': stage}, f)


def fit_final(data, source, directory, smoke=False):
    directory = Path(directory)
    run, selected = load_selection(directory, smoke)
    if sha256(source) != run['training_data']['sha256']:
        raise ValueError('Training dataset differs from development')
    assignments = pd.read_csv(directory/'fold_assignments.csv', dtype={'audio_id': str, 'speaker_id': str})
    if not assignments.equals(make_folds(data)):
        raise ValueError('Training clips, speakers or folds differ from development')
    begin_stage(directory, 'fit')
    indices = np.arange(len(data.metadata))
    state = fit_features(data, indices)
    X = transform_features(data, indices, state)
    y = data.metadata.wer.to_numpy(dtype=float)
    write_json(directory/'final_train_state.json', state)
    data.metadata[['audio_id', 'speaker_id']].to_csv(directory/'final_train_ids.csv.gz', index=False)
    models_dir = directory/'models'
    models_dir.mkdir()
    artifacts, diagnostics = [], []
    for model, config in selected['final_pairs']:
        estimator = make_model(model, smoke, run['n_jobs'])
        inputs = model_inputs(X, state, model, config)
        started = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always', ConvergenceWarning)
            estimator.fit(inputs, y)
        last = estimator.steps[-1][1] if hasattr(estimator, 'steps') else estimator
        diagnostics.append({'model': model, 'feature_config': config,
                            'fit_seconds': time.perf_counter()-started,
                            'iterations': getattr(last, 'n_iter_', None),
                            'training_loss': getattr(last, 'loss_', None),
                            'convergence_warning': any(issubclass(w.category, ConvergenceWarning) for w in caught),
                            'warnings': ' | '.join(str(w.message) for w in caught)})
        filename = f'{model}__{config}.joblib'
        path = models_dir/filename
        joblib.dump(estimator, path, compress=3)
        artifacts.append({'model': model, 'feature_config': config, 'filename': filename,
                          'sha256': sha256(path), 'columns': [] if model in BASELINE_NAMES else inputs.columns.tolist()})
        print(f'Fitted {model} / {config}', flush=True)
    pd.DataFrame(diagnostics).to_csv(directory/'final_fit_diagnostics.csv', index=False)
    write_json(directory/'fitted_models.json', {'smoke': smoke,
               'selection_sha256': sha256(directory/'selected_models.json'),
               'state_sha256': sha256(directory/'final_train_state.json'),
               'train_ids_sha256': sha256(directory/'final_train_ids.csv.gz'),
               'models': artifacts})
    return artifacts


def evaluate_final(data, source, directory, smoke=False):
    """Load frozen state/models. Never call fit on evaluation observations."""
    directory = Path(directory)
    run, selected = load_selection(directory, smoke)
    manifest = read_json(directory/'fitted_models.json')
    if manifest['smoke'] != smoke:
        raise ValueError('Model run type mismatch')
    for key, filename in [('selection_sha256', 'selected_models.json'),
                          ('state_sha256', 'final_train_state.json'),
                          ('train_ids_sha256', 'final_train_ids.csv.gz')]:
        if manifest[key] != sha256(directory/filename):
            raise ValueError(f'Frozen artifact hash mismatch: {filename}')
    if [[m['model'], m['feature_config']] for m in manifest['models']] != selected['final_pairs']:
        raise ValueError('Frozen model manifest differs from selection')
    train_ids = pd.read_csv(directory/'final_train_ids.csv.gz', dtype={'audio_id': str, 'speaker_id': str})
    require_disjoint(train_ids, data.metadata)
    if smoke:
        expected = pd.read_csv(directory/'smoke_holdout_ids.csv', dtype={'audio_id': str, 'speaker_id': str})
        pd.testing.assert_frame_equal(expected, data.metadata[['audio_id','speaker_id']])
        if sha256(source) != run['training_data']['sha256']:
            raise ValueError('Smoke holdout must come from the reserved preliminary source')
    elif sha256(source) == run['training_data']['sha256']:
        raise ValueError('Evaluation source is the development dataset')
    # Validate before loading serialized estimators. Load only trusted local artifacts.
    for entry in manifest['models']:
        expected = f"{entry['model']}__{entry['feature_config']}.joblib"
        if entry['filename'] != expected or entry['sha256'] != sha256(directory/'models'/expected):
            raise ValueError('Frozen model hash or filename mismatch')
    begin_stage(directory, 'evaluate')
    state = read_json(directory/'final_train_state.json')
    X = transform_features(data, np.arange(len(data.metadata)), state)
    predictions = {}
    for entry in manifest['models']:
        pair = (entry['model'], entry['feature_config'])
        inputs = model_inputs(X, state, *pair)
        columns = [] if pair[0] in BASELINE_NAMES else inputs.columns.tolist()
        if columns != entry['columns']:
            raise ValueError('Frozen predictor schema mismatch')
        estimator = joblib.load(directory/'models'/entry['filename'])
        predictions[pair] = predict_wer(estimator, inputs)
    summary = summarize(data.metadata, predictions)
    # Sorted for presentation only: never select models from test performance.
    summary['preselected_best_cv'] = [list(p) == selected['best_predictive_model']
                                     for p in zip(summary.model, summary.feature_config)]
    summary.to_csv(directory/'test_metrics.csv', index=False)
    save_predictions(directory, 'test', data.metadata, predictions)
    compare_predictions(data.metadata, predictions, selected['primary_family'], False, smoke).to_csv(
        directory/'test_comparisons.csv', index=False)
    write_json(directory/'evaluation_complete.json', {'smoke': smoke,
               'test_data': dataset_record(source, data, 'preliminary_holdout' if smoke else 'test-other'),
               'fitted_models_sha256': sha256(directory/'fitted_models.json'),
               'n_models': len(predictions), 'selection_unchanged': True})
    print(f'Evaluation complete: {len(predictions)} frozen models, {len(data.metadata):,} clips.', flush=True)
    return predictions


# ========== COMMAND LINE ==========


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    for mode in ('smoke', 'cv'):
        p = sub.add_parser(mode)
        p.add_argument('--train', type=Path, required=True)
        p.add_argument('--output-dir', type=Path, required=True)
        p.add_argument('--n-jobs', type=int, default=1, help='Random Forest workers; -1 uses all CPUs')
        p.add_argument('--threads', type=int, default=1, help='BLAS/OpenMP threads per process')
        if mode == 'smoke':
            p.add_argument('--max-speakers', type=int, default=30, help='Development speakers')
            p.add_argument('--test-speakers', type=int, default=5, help='Reserved preliminary speakers')
    p = sub.add_parser('fit')
    p.add_argument('--train', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    p = sub.add_parser('evaluate')
    p.add_argument('--test', type=Path, required=True)
    p.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode in ('smoke', 'cv'):
        if args.output_dir.exists():
            raise FileExistsError(f'Use a new output directory: {args.output_dir}')
        if args.n_jobs == 0 or args.n_jobs < -1 or args.threads < 1:
            parser.error('Use positive thread/worker counts, or -1 for --n-jobs')
        with threadpool_limits(limits=args.threads):
            if args.mode == 'smoke':
                print('SMOKE ONLY: reduced budgets; no final performance claims.', flush=True)
                train_frame, test_frame = smoke_split(read_frame(args.train), args.max_speakers, args.test_speakers)
                train, test = prepare_dataset(train_frame), prepare_dataset(test_frame)
                run_development(train, args.train, args.output_dir, True, args.n_jobs, args.threads, test)
                fit_final(train, args.train, args.output_dir, True)
                evaluate_final(test, args.train, args.output_dir, True)
            else:
                validate_declared_path(args.train, 'train-other-500')
                run_development(read_dataset(args.train), args.train, args.output_dir,
                                False, args.n_jobs, args.threads)
    else:
        # Check the run before opening either dataset, especially test-other.
        run, _ = load_selection(args.run_dir, False)
        with threadpool_limits(limits=run['threads']):
            if args.mode == 'fit':
                validate_declared_path(args.train, 'train-other-500')
                if (args.run_dir/'fit_started.json').exists():
                    raise FileExistsError('Final fitting already started for this run')
                if sha256(args.train) != run['training_data']['sha256']:
                    raise ValueError('Training dataset differs from development')
                fit_final(read_dataset(args.train), args.train, args.run_dir)
            else:
                validate_declared_path(args.test, 'test-other')
                if not (args.run_dir/'fitted_models.json').exists():
                    raise ValueError('Complete final fitting before opening test-other')
                if (args.run_dir/'evaluate_started.json').exists():
                    raise FileExistsError('Evaluation already started for this run')
                evaluate_final(read_dataset(args.test), args.test, args.run_dir)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
