"""Reference-free WER estimation (question 3).

Can a clip's WER be estimated without its reference transcript, using only
Whisper's own output, its confidence (avg_logprob) and the clip length?
The estimate is compared with features computed from the reference text.

Never read by the hypothesis features: reference_text, wer, word_errors,
reference_words, substitutions, deletions, insertions, processing_seconds.
"""

import argparse
import math
import re
import sys
import time
import warnings
import zlib
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib as _mpl
_mpl.rcParams['svg.hashsalt'] = 'cs506'  # stable SVG element ids, so reruns give identical files
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import experiments as ex  # noqa: E402
import features as ft  # noqa: E402

SEED = ft.SEED
HYP_INPUT_COLUMNS = ['predicted_text', 'avg_logprob', 'audio_seconds']
HYP_TEXT = ['n_hyp_words', 'hyp_chars_per_word', 'words_per_second', 'chars_per_second',
            'hyp_empty', 'hyp_mean_zipf', 'hyp_share_low_zipf', 'hyp_share_not_in_cmudict',
            'hyp_share_digit', 'hyp_compression_ratio', 'hyp_max_trigram_repeat',
            'hyp_share_repeated_words']
CONFIDENCE = ['avg_logprob', 'logprob_missing']
DURATION = ['audio_seconds']
LOW_ZIPF = 3.0
MODELS = ('hist_gradient_boosting', 'ridge')
PRIMARY = ('hist_gradient_boosting', 'hypothesis_all')
CONFIG_ORDER = ['median_constant', 'mean_constant', 'reference_text', 'confidence_only',
                'hypothesis_text', 'hypothesis_all', 'upper_bound']
COMPARISONS = [('median_constant', 'hypothesis_all'), ('reference_text', 'hypothesis_all'),
               ('reference_text', 'confidence_only'), ('confidence_only', 'hypothesis_all'),
               ('hypothesis_all', 'upper_bound')]
OKABE = {'blue': '#0072B2', 'orange': '#E69F00', 'green': '#009E73', 'sky': '#56B4E9',
         'vermillion': '#D55E00', 'purple': '#CC79A7', 'grey': '#7f7f7f'}

_NORMALIZER = None
_ZIPF = {}
_CMU = None


# ========== HYPOTHESIS FEATURES ==========

def _normalizer():
    global _NORMALIZER
    if _NORMALIZER is None:
        from whisper.normalizers import EnglishTextNormalizer
        _NORMALIZER = EnglishTextNormalizer()
    return _NORMALIZER


def _zipf(word):
    value = _ZIPF.get(word)
    if value is None:
        from wordfreq import zipf_frequency
        value = _ZIPF[word] = zipf_frequency(word, 'en')
    return value


def _cmu_words():
    global _CMU
    if _CMU is None:
        import cmudict
        _CMU = set(cmudict.dict())
    return _CMU


def compression_ratio(text):
    """Whisper's repetition check: raw bytes over compressed bytes (>2.4 flags a loop)."""
    data = text.encode('utf-8')
    return len(data) / len(zlib.compress(data)) if data else 1.0


def max_trigram_repeat(words):
    """Highest count of any word trigram (0 when there are fewer than three words)."""
    if len(words) < 3:
        return 0
    return max(Counter(zip(words, words[1:], words[2:])).values())


def share_repeated_words(words):
    """Share of word tokens that repeat an earlier token in the same clip."""
    return 1 - len(set(words)) / len(words) if words else 0.0


def text_features(text, normalize):
    """Features of one hypothesis string (no confidence, no duration)."""
    raw = '' if text is None or (isinstance(text, float) and math.isnan(text)) else str(text)
    words = normalize(raw).split()
    n = len(words)
    cmu = _cmu_words()
    chars = sum(len(w) for w in words)
    zipfs = [_zipf(w) for w in words]
    return {'n_hyp_words': n,
            'hyp_chars_per_word': chars / n if n else 0.0,
            'hyp_empty': float(n == 0),
            'hyp_mean_zipf': float(np.mean(zipfs)) if n else 0.0,
            'hyp_share_low_zipf': sum(z < LOW_ZIPF for z in zipfs) / n if n else 0.0,
            'hyp_share_not_in_cmudict': sum(w not in cmu for w in words) / n if n else 0.0,
            'hyp_share_digit': sum(any(c.isdigit() for c in w) for w in words) / n if n else 0.0,
            'hyp_compression_ratio': compression_ratio(raw),
            'hyp_max_trigram_repeat': max_trigram_repeat(words),
            'hyp_share_repeated_words': share_repeated_words(words),
            '_chars': chars}


def hypothesis_features(df, normalize=None):
    """Feature matrix from predicted_text, avg_logprob and audio_seconds only.

    Only those three columns are touched, so reference columns cannot leak in.
    avg_logprob stays NaN here; impute_logprob fills it with a training statistic.
    """
    missing = set(HYP_INPUT_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    sub = df[HYP_INPUT_COLUMNS]
    if normalize is None:
        from collect_data import normalize_text
        normalizer = _normalizer()
        normalize = lambda s: normalize_text(s, normalizer)  # noqa: E731
    rows = [text_features(t, normalize) for t in sub['predicted_text']]
    out = pd.DataFrame(rows, index=df.index)
    seconds = pd.to_numeric(sub['audio_seconds'], errors='raise').to_numpy(dtype=float)
    if not (np.isfinite(seconds).all() and (seconds > 0).all()):
        raise ValueError('audio_seconds must be finite and positive')
    out['audio_seconds'] = seconds
    out['words_per_second'] = out['n_hyp_words'] / seconds
    out['chars_per_second'] = out.pop('_chars') / seconds
    out['avg_logprob'] = pd.to_numeric(sub['avg_logprob'], errors='coerce').to_numpy(dtype=float)
    out['logprob_missing'] = out['avg_logprob'].isna().astype(float)
    return out[HYP_TEXT + DURATION + ['avg_logprob', 'logprob_missing']]


def logprob_median(hyp):
    values = hyp['avg_logprob'].dropna()
    return float(values.median()) if len(values) else 0.0


def impute_logprob(hyp, median):
    """Fill missing avg_logprob with a training-fold median (flag column already set)."""
    out = hyp.copy()
    out['avg_logprob'] = out['avg_logprob'].fillna(median)
    if not np.isfinite(out.to_numpy(dtype=float)).all():
        raise ValueError('Non-finite hypothesis feature')
    return out


def config_columns(ref_columns):
    """Predictor allowlists per configuration (reference columns from features.py)."""
    text = list(HYP_TEXT)
    return {'reference_text': list(ref_columns),
            'confidence_only': CONFIDENCE + DURATION,
            'hypothesis_text': text,
            'hypothesis_all': text + CONFIDENCE + DURATION,
            'upper_bound': text + CONFIDENCE + DURATION + list(ref_columns)}


# ========== DATA LOADING AND ALIGNMENT ==========

def read_raw(path):
    cols = ['audio_id', 'speaker_id'] + HYP_INPUT_COLUMNS + ['wer']
    df = pd.read_csv(path, usecols=lambda c: c in cols or c == 'reference_text',
                     keep_default_na=False, dtype={'audio_id': str, 'speaker_id': str})
    return df


def align_raw(raw, metadata):
    """Reorder raw rows to the processed data's order, checking IDs, speakers and WER."""
    if raw.audio_id.duplicated().any():
        raise ValueError('Duplicate audio IDs in raw file')
    indexed = raw.set_index('audio_id')
    missing = set(metadata.audio_id) - set(indexed.index)
    if missing:
        raise ValueError(f'{len(missing)} processed clips are missing from the raw file')
    aligned = indexed.loc[metadata.audio_id].reset_index()
    if not aligned.speaker_id.eq(metadata.speaker_id.to_numpy()).all():
        raise ValueError('Speaker IDs differ between raw and processed data')
    raw_wer = pd.to_numeric(aligned.wer, errors='raise').to_numpy(dtype=float)
    if not np.allclose(raw_wer, metadata.wer.to_numpy(dtype=float), atol=1e-9):
        raise ValueError('WER differs between raw and processed data')
    return aligned


def keep_speakers(frame, max_speakers):
    """Keep whole speakers, chosen with a fixed seed."""
    if not max_speakers:
        return frame
    speakers = sorted(frame.speaker_id.astype(str).unique())
    if max_speakers < ft.N_FOLDS:
        raise ValueError('--max-speakers must be at least 5')
    chosen = set(np.random.default_rng(SEED).permutation(speakers)[:max_speakers])
    return frame[frame.speaker_id.astype(str).isin(chosen)].copy()


def load_train(raw_path, processed_path, max_speakers=None):
    processed = pd.read_csv(processed_path, usecols=ft.REQUIRED, keep_default_na=False,
                            dtype={'audio_id': str, 'speaker_id': str})
    processed = keep_speakers(processed, max_speakers)
    data = ft.prepare_dataset(processed)
    raw = align_raw(read_raw(raw_path), data.metadata)
    return data, raw


def load_test(raw_path):
    """Test-other raw results, with reference features built in memory (None if impossible)."""
    from preprocess_data import add_phonemes
    raw = read_raw(raw_path)
    raw = raw.sort_values('audio_id').reset_index(drop=True)
    try:
        frame = add_phonemes(raw[['audio_id', 'speaker_id', 'wer', 'reference_text']])
        data = ft.prepare_dataset(frame)
        raw = align_raw(raw, data.metadata)
    except ValueError as error:
        print(f'Reference features unavailable for {raw_path}: {error}', flush=True)
        data = None
    return data, raw


# ========== METRICS ==========

def safe_corr(func, a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return float('nan')
    return float(func(a, b)[0])


def full_metrics(actual, predicted, speakers):
    out = ex.regression_metrics(actual, predicted)
    out['pearson'] = safe_corr(pearsonr, actual, predicted)
    out['spearman'] = safe_corr(spearmanr, actual, predicted)
    out['speaker_macro_mae'] = ex.speaker_macro_mae(actual, predicted, speakers)
    return out


def speaker_boot_mae(actual, predicted, speakers, n_boot=2000, seed=SEED):
    """MAE with a speaker-cluster bootstrap 95% interval."""
    err = pd.DataFrame({'s': np.asarray(speakers), 'e': np.abs(np.asarray(actual) - np.asarray(predicted))})
    g = err.groupby('s').e.agg(['sum', 'size'])
    s, n = g['sum'].to_numpy(float), g['size'].to_numpy(float)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(s), size=(n_boot, len(s)))
    boots = s[ids].sum(axis=1) / n[ids].sum(axis=1)
    low, high = np.quantile(boots, [.025, .975])
    return float(s.sum() / n.sum()), float(low), float(high)


def triage_precision(actual, predicted, fraction=0.1):
    """Share of the top-`fraction` predicted clips that are in the true worst `fraction`."""
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    k = max(1, int(math.ceil(fraction * len(actual))))
    worst = set(np.argsort(-actual, kind='stable')[:k])
    flagged = np.argsort(-predicted, kind='stable')[:k]
    return sum(i in worst for i in flagged) / k


def triage_boot(actual, predicted, speakers, n_boot=1000, seed=SEED):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    speakers = np.asarray(speakers)
    groups = [np.flatnonzero(speakers == s) for s in np.unique(speakers)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        vals.append(triage_precision(actual[idx], predicted[idx]))
    return tuple(map(float, np.quantile(vals, [.025, .975])))


def practical_views(actual, predicted, speakers):
    actual, predicted = np.asarray(actual, float), np.asarray(predicted, float)
    frame = pd.DataFrame({'s': np.asarray(speakers), 'a': actual, 'p': predicted})
    by = frame.groupby('s')[['a', 'p']].mean()
    low, high = triage_boot(actual, predicted, speakers)
    return {'n_speakers': len(by),
            'speaker_mean_pearson': safe_corr(pearsonr, by.a, by.p),
            'speaker_mean_spearman': safe_corr(spearmanr, by.a, by.p),
            'triage_precision_top10': triage_precision(actual, predicted),
            'triage_ci_low': low, 'triage_ci_high': high,
            'triage_random_expected': 0.1,
            'mean_predicted_wer': float(predicted.mean()),
            'mean_actual_wer': float(actual.mean())}


# ========== FITTING ==========

def build_matrices(data_train, hyp_train, train_idx, data_other, hyp_other, other_idx):
    """All candidate columns for training and evaluation rows, fitted on training rows only.

    data_other may be None (no reference features); then only hypothesis columns exist.
    """
    median = logprob_median(hyp_train.iloc[train_idx])
    xtr = impute_logprob(hyp_train.iloc[train_idx].reset_index(drop=True), median)
    xo = impute_logprob(hyp_other.iloc[other_idx].reset_index(drop=True), median)
    ref_cols = []
    if data_other is not None:
        state = ft.fit_features(data_train, train_idx)
        ref_cols = ft.feature_columns(state)['text_coverage']
        rtr = ft.transform_features(data_train, train_idx, state)[ref_cols]
        ro = ft.transform_features(data_other, other_idx, state)[ref_cols]
        if set(rtr.columns) & set(xtr.columns):
            raise RuntimeError('Column name collision between reference and hypothesis features')
        xtr = pd.concat([xtr, rtr], axis=1)
        xo = pd.concat([xo, ro], axis=1)
    return xtr, xo, ref_cols, median


def fit_predict(model_name, X_train, y_train, X_other):
    model = ex.make_model(model_name)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(X_train, y_train)
    return model, ex.predict_wer(model, X_other)


def run_configs(xtr, ytr, xo, ref_cols, models=MODELS, keep=None):
    """Predictions for every configuration x model. Returns ({(model, config): pred}, fitted)."""
    cols = config_columns(ref_cols) if ref_cols else {
        k: v for k, v in config_columns([]).items() if k not in ('reference_text', 'upper_bound')}
    preds, fitted = {}, {}
    for name in ('median', 'mean'):
        _, p = fit_predict(name, np.zeros((len(xtr), 1)), ytr, np.zeros((len(xo), 1)))
        preds[(name, f'{name}_constant')] = p
    for model_name in models:
        for config, columns in cols.items():
            model, p = fit_predict(model_name, xtr[columns], ytr, xo[columns])
            preds[(model_name, config)] = p
            fitted[(model_name, config)] = model
    return preds, fitted


def constant_pair(config):
    return ('median' if config == 'median_constant' else 'mean', config)


def lookup(preds, model_name, config):
    return preds[constant_pair(config)] if config.endswith('_constant') else preds[(model_name, config)]


# ========== CROSS-VALIDATION ==========

def run_cv(data, hyp, folds):
    n = len(data.metadata)
    y = data.metadata.wer.to_numpy(dtype=float)
    groups = data.metadata.speaker_id.to_numpy()
    oof = {}
    keep_fold0 = None
    for fold in range(ft.N_FOLDS):
        train = np.flatnonzero(folds.fold.to_numpy() != fold)
        val = np.flatnonzero(folds.fold.to_numpy() == fold)
        ex.require_disjoint(data.metadata.iloc[train], data.metadata.iloc[val])
        xtr, xv, ref_cols, _ = build_matrices(data, hyp, train, data, hyp, val)
        preds, fitted = run_configs(xtr, y[train], xv, ref_cols)
        for key, p in preds.items():
            oof.setdefault(key, np.full(n, np.nan))[val] = p
        if fold == 0:
            keep_fold0 = (fitted[PRIMARY], xv[config_columns(ref_cols)['hypothesis_all']], y[val])
        print(f'CV fold {fold + 1}/{ft.N_FOLDS}: {len(train):,} train, {len(val):,} validation clips',
              flush=True)
    for key, p in oof.items():
        if not np.isfinite(p).all():
            raise RuntimeError(f'Missing out-of-fold predictions: {key}')
    return oof, keep_fold0


def summarise(metadata, preds, label):
    """One row per (model, config): metrics and MAE interval."""
    y = metadata.wer.to_numpy(dtype=float)
    s = metadata.speaker_id.to_numpy()
    rows = []
    for config in CONFIG_ORDER:
        models = (constant_pair(config)[0],) if config.endswith('_constant') else MODELS
        for model in models:
            key = constant_pair(config) if config.endswith('_constant') else (model, config)
            if key not in preds:
                continue
            m = full_metrics(y, preds[key], s)
            mae, lo, hi = speaker_boot_mae(y, preds[key], s)
            rows.append({'evaluation': label, 'model': model, 'config': config,
                         'n_clips': len(y), 'n_speakers': len(set(s)), **m,
                         'mae_ci_low': lo, 'mae_ci_high': hi})
    return pd.DataFrame(rows)


def compare(metadata, preds, label, folds=None, n_perm=10000):
    rows = []
    for model in MODELS:
        for a, b in COMPARISONS:
            ka = constant_pair(a) if a.endswith('_constant') else (model, a)
            kb = (model, b)
            if ka not in preds or kb not in preds:
                continue
            fa = ex.prediction_frame(metadata, (model, a), preds[ka], folds)
            fb = ex.prediction_frame(metadata, (model, b), preds[kb], folds)
            stats = ex.paired_statistics(fa, fb, n_perm=n_perm)
            rows.append({'evaluation': label, 'model': model, 'first': a, 'second': b, **stats})
    return pd.DataFrame(rows)


# ========== FIGURES ==========

def save_figure(fig, name, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(fig_dir / f'estimate_{name}.{ext}', dpi=160, bbox_inches='tight',
                    metadata={'Date': None} if ext == 'svg' else None)
    import matplotlib.pyplot as plt
    plt.close(fig)


def fig_mae(cv, test, fig_dir):
    import matplotlib.pyplot as plt
    labels = [c for c in CONFIG_ORDER if c in set(cv.config)]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    sets = [('Cross-validation (training speakers)', cv, OKABE['blue'])]
    if test is not None and len(test):
        sets.append(('Independent test-other', test, OKABE['orange']))
    height = 0.8 / len(sets)
    for j, (name, frame, colour) in enumerate(sets):
        for i, config in enumerate(labels):
            sub = frame[(frame.config == config) & (frame.model.isin(['median', 'mean', MODELS[0]]))]
            if sub.empty:
                continue
            r = sub.iloc[0]
            y = i + (j - (len(sets) - 1) / 2) * height
            ax.errorbar(r.mae, y, xerr=[[r.mae - r.mae_ci_low], [r.mae_ci_high - r.mae]], fmt='o',
                        color=colour, ecolor=colour, capsize=3, lw=1.5, ms=6,
                        label=name if i == 0 else None)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    ax.set_xlabel('Mean absolute error of predicted clip WER (WER units, lower is better; '
                  'dots with 95% speaker-bootstrap intervals)')
    h = cv[(cv.model == MODELS[0]) & (cv.config == 'hypothesis_all')].mae.iloc[0]
    r = cv[(cv.model == MODELS[0]) & (cv.config == 'reference_text')].mae.iloc[0]
    m = cv[cv.config == 'median_constant'].mae.iloc[0]
    ax.set_title(f'Cross-validated MAE: Whisper-output features {h:.3f}, reference-text features '
                 f'{r:.3f}, median guess {m:.3f}', fontsize=10)
    ax.legend(loc='lower right', fontsize=8)
    save_figure(fig, 'mae_by_config', fig_dir)


def fig_scatter(actual, predicted, metrics, fig_dir):
    import matplotlib.pyplot as plt
    cap = 1.0
    fig, ax = plt.subplots(figsize=(5.6, 5))
    shown = (actual <= cap) & (predicted <= cap)
    hb = ax.hexbin(actual[shown], predicted[shown], gridsize=45, bins='log', mincnt=1, cmap='viridis',
                   extent=(0, cap, 0, cap))
    ax.plot([0, cap], [0, cap], color=OKABE['vermillion'], lw=1.2, label='y = x')
    ax.set_xlim(0, cap)
    ax.set_ylim(0, cap)
    ax.set_xlabel('Actual clip WER (axes clipped at 1.0)')
    ax.set_ylabel('Predicted clip WER, no reference used')
    ax.set_title(f'Test-other: Pearson r = {metrics["pearson"]:.2f}, MAE = {metrics["mae"]:.3f}\n'
                 f'({int((~shown).sum())} of {len(actual):,} clips above 1.0 not shown)', fontsize=10)
    fig.colorbar(hb, ax=ax, label='clips per cell (log scale)')
    ax.legend(loc='upper left', fontsize=8)
    save_figure(fig, 'predicted_vs_actual', fig_dir)


def fig_importance(imp, source, fig_dir):
    import matplotlib.pyplot as plt
    imp = imp.sort_values('importance_mae_increase')
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp.feature, imp.importance_mae_increase, xerr=imp.importance_std,
            color=OKABE['blue'], ecolor='black', capsize=2)
    ax.set_xlabel('Increase in MAE when the feature is shuffled (WER units)')
    top = imp.iloc[-1]
    ax.set_title(f'{top.feature} matters most (permutation importance, {source})', fontsize=10)
    save_figure(fig, 'permutation_importance', fig_dir)


def fig_triage(practical, fig_dir):
    import chart_style as cs
    sub = practical[practical.model == MODELS[0]]
    rows = [('reference_text', 'Using the correct transcript (length, word rarity, dictionary coverage)', cs.BLUE),
            ('confidence_only', "Using only Whisper's confidence and the clip's length", cs.RED),
            ('hypothesis_all', '+ the words Whisper wrote', cs.RED)]
    rows = [r for r in rows if r[0] in set(sub.config)]
    fig, ax = cs.canvas(8.2, 1.0 * len(rows) + 2.3, left=0.15, right=0.5, top=1.0, bottom=1.05)
    y = 0.0
    for config, label, colour in rows:
        r = sub[sub.config == config].iloc[0]
        v, lo, hi = (r.triage_precision_top10 * 100, r.triage_ci_low * 100, r.triage_ci_high * 100)
        ax.text(0, y + 0.3, label, fontsize=9.5, color=cs.INK, va='bottom', zorder=5, path_effects=cs.HALO)
        ax.barh(y, v, height=0.38, color=colour, zorder=2)
        ax.plot([lo, hi], [y, y], color=cs.INK, lw=0.9, zorder=3)
        ax.plot([lo, lo, None, hi, hi], [y - 0.07, y + 0.07, None, y - 0.07, y + 0.07], color=cs.INK, lw=0.9, zorder=3)
        ax.text(hi + 1, y, f'{v:.0f}%', fontsize=10, fontweight='bold', color=cs.INK, va='center')
        y -= 1.0
    rnd = float(sub.triage_random_expected.iloc[0]) * 100 if 'triage_random_expected' in sub else 10
    for yb in np.arange(len(rows)) * -1.0:   # marker across each bar, leaving the labels clear
        ax.plot([rnd, rnd], [yb - 0.27, yb + 0.27], color=cs.INK, lw=1.2, ls=(0, (2, 1.5)), zorder=4)
    ax.plot([rnd, rnd], [y + 0.25, y + 0.65], color=cs.INK, lw=1.2, ls=(0, (2, 1.5)), zorder=4)
    ax.text(rnd + 0.8, y + 0.45, f'Checking clips at random: {rnd:.0f}%', fontsize=8.5, color=cs.INK, va='center',
            path_effects=cs.HALO)
    ax.set_ylim(y + 0.2, 0.72)
    ax.set_xlim(0, 70)
    ax.set_yticks([])
    ax.set_xticks(range(0, 71, 10))
    ax.set_xticklabels([f'{t}%' for t in range(0, 71, 10)])
    cs.grid(ax, 'x')
    ax.axvline(0, color=cs.BASELINE, lw=0.8)
    cs.header(fig, "Whisper's confidence alone finds half of the worst transcripts",
              'Each method flags the 10% of clips it expects to be worst. Bars: how many of those really are in the worst 10%.')
    cs.footer(fig, 'Source: 2,939 LibriSpeech test-other clips from 33 speakers, Whisper base.en; gradient boosting '
                   'trained on train-other-500. Black lines: 95% intervals\nfrom resampling speakers. Because the flagged and '
                   'the worst groups are the same size, this share is also the share of the worst clips that get caught.')
    cs.save(fig, fig_dir / 'estimate_triage_precision')
# ========== SUMMARY ==========

def fmt(x, d=3):
    return 'n/a' if x is None or (isinstance(x, float) and math.isnan(x)) else f'{x:.{d}f}'


def md_table(frame, cols):
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    for _, r in frame.iterrows():
        lines.append('| ' + ' | '.join(fmt(r[c], 4 if c == 'p_value' else 3) if isinstance(r[c], (float, np.floating)) else str(r[c])
                                       for c in cols) + ' |')
    return '\n'.join(lines)


def write_summary(path, ctx):
    cv, cvc = ctx['cv'], ctx['cv_comp']
    L = ['# Reference-free WER estimation (question 3)', '',
         'Can a clip\'s WER be estimated without its reference transcript, using only Whisper\'s own '
         'output, its confidence (avg_logprob) and the clip length? Compared with features from the '
         'reference text. Positive delta = second configuration is better (lower MAE).', '',
         f'Command: `{ctx["command"]}`', f'Run time: {ctx["minutes"]:.1f} minutes.',
         f'Training data: {ctx["n_train"]:,} clips, {ctx["n_speakers"]} speakers, five speaker-grouped folds (seed 42).', '']
    hg = cv[cv.model.isin(['median', 'mean', MODELS[0]])]
    L += ['## Cross-validation (primary model: histogram gradient boosting)', '',
          md_table(hg, ['config', 'mae', 'mae_ci_low', 'mae_ci_high', 'rmse', 'r2', 'pearson',
                        'spearman', 'speaker_macro_mae']), '']
    h = hg[hg.config == 'hypothesis_all'].iloc[0]
    m = cv[cv.config == 'median_constant'].iloc[0]
    r = hg[hg.config == 'reference_text'].iloc[0]
    c = hg[hg.config == 'confidence_only'].iloc[0]
    u = hg[hg.config == 'upper_bound'].iloc[0]
    L += ['Findings (cross-validation):', '',
          f'- Features from Whisper\'s output reach MAE {fmt(h.mae)} against {fmt(m.mae)} for the median guess '
          f'and {fmt(r.mae)} for reference-text features. Pearson correlation with true clip WER is {fmt(h.pearson, 2)}.',
          f'- Confidence and duration alone give MAE {fmt(c.mae)}; adding the text features of the output '
          f'gives {fmt(h.mae)}. Adding reference features on top gives {fmt(u.mae)}.', '']
    L += ['Paired comparisons (speaker-cluster bootstrap, 95% interval on delta MAE):', '',
          md_table(cvc[cvc.model == MODELS[0]],
                   ['first', 'second', 'control_mae', 'extended_mae', 'delta_mae', 'delta_ci_low',
                    'delta_ci_high', 'relative_mae_improvement', 'p_value']), '']
    if ctx['test'] is not None:
        t, tc, tp = ctx['test'], ctx['test_comp'], ctx['test_practical']
        th = t[(t.model == MODELS[0]) & (t.config == 'hypothesis_all')].iloc[0]
        tm = t[t.config == 'median_constant'].iloc[0]
        L += [f'## Independent test (test-other, base.en, {int(th.n_clips):,} clips, {int(th.n_speakers)} speakers)', '',
              'Models fitted once on all training clips; the choice (HGB hypothesis_all) was fixed in advance. '
              'The test file was transcribed with the newer collector. Model, precision, decoding and the '
              'duration-weighted avg_logprob definition match the legacy training run; the per-clip seed '
              'formula differs, which matters only for clips where Whisper falls back to sampling.', '',
              md_table(t[t.model.isin(['median', 'mean', MODELS[0]])],
                       ['config', 'mae', 'mae_ci_low', 'mae_ci_high', 'rmse', 'r2', 'pearson',
                        'spearman', 'speaker_macro_mae']), '',
              'Paired comparisons (sign-flip p-value, 10,000 permutations):', '',
              md_table(tc[tc.model == MODELS[0]],
                       ['first', 'second', 'control_mae', 'extended_mae', 'delta_mae', 'delta_ci_low',
                        'delta_ci_high', 'relative_mae_improvement', 'p_value']), '',
              'Practical views (HGB):', '',
              md_table(tp[tp.model == MODELS[0]],
                       ['config', 'speaker_mean_pearson', 'speaker_mean_spearman', 'triage_precision_top10',
                        'triage_ci_low', 'triage_ci_high', 'mean_predicted_wer', 'mean_actual_wer']), '',
              f'- Test MAE {fmt(th.mae)} against {fmt(tm.mae)} for the median guess; clip-level Pearson {fmt(th.pearson, 2)}.', '']
    else:
        L += ['## Independent test', '', 'No test-other file was available when this run finished.', '']
    if ctx['transfer'] is not None:
        L += ['## Transfer to other Whisper sizes (exploratory)', '',
              'The base.en-trained hypothesis_all model applied unchanged to other models\' test-other '
              'transcripts. Not a planned comparison; interpret with care.', '',
              md_table(ctx['transfer'], ['model_size', 'n_clips', 'mae', 'median_baseline_mae', 'pearson', 'mean_actual_wer']), '']
    L += ['## Permutation importance', '',
          f'Computed on {ctx["importance_source"]}. See permutation_importance.csv.', '']
    L += ['## Limitations', '',
          '- Audio is read LibriSpeech; results may not carry to noisy or spontaneous speech.',
          '- Hypothesis features use Whisper base.en output; avg_logprob from other models is not calibrated alike.',
          '- Training transcripts come from an older collection run than test-other (see above).',
          '- Intervals resample speakers, so they reflect speaker variation, not model-fitting randomness.', '']
    path.write_text('\n'.join(L), encoding='utf-8')


# ========== MAIN ==========

def model_size(path):
    m = re.search(r'_(tiny|base|small)\.en', Path(path).name)
    return m.group(1) + '.en' if m else Path(path).stem


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--train-raw', required=True, type=Path)
    parser.add_argument('--train-processed', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--test-raw', nargs='*', default=[], type=Path)
    parser.add_argument('--max-speakers', type=int, default=None)
    parser.add_argument('--figure-dir', type=Path, default=None)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args(argv)
    started = time.time()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    fig_dir = args.figure_dir or out.parent / 'figures'

    with threadpool_limits(limits=args.threads):
        print('Loading training data', flush=True)
        data, raw = load_train(args.train_raw, args.train_processed, args.max_speakers)
        print(f'{len(data.metadata):,} clips, {data.metadata.speaker_id.nunique()} speakers', flush=True)
        hyp = hypothesis_features(raw)
        folds = ft.make_folds(data)
        if not folds.audio_id.equals(data.metadata.audio_id):
            raise RuntimeError('Fold table not aligned with data')

        oof, fold0 = run_cv(data, hyp, folds)
        meta = data.metadata
        cv = summarise(meta, oof, 'cv')
        # No p-values in CV: fold models share training data (same rule as experiments.py).
        cv_comp = compare(meta, oof, 'cv', folds=folds.fold.to_numpy(), n_perm=0)
        cv.to_csv(out / 'cv_summary.csv', index=False)
        cv_comp.to_csv(out / 'cv_comparisons.csv', index=False)

        # ----- independent test -----
        ctx = {'cv': cv, 'cv_comp': cv_comp, 'test': None, 'transfer': None,
               'n_train': len(meta), 'n_speakers': meta.speaker_id.nunique()}
        for p in args.test_raw:
            if not p.exists():
                print(f'WARNING: test file not found, skipped: {p}', flush=True)
        base_path = next((p for p in args.test_raw if model_size(p) == 'base.en' and p.exists()), None)
        others = [p for p in args.test_raw if model_size(p) != 'base.en' and p.exists()]
        all_idx = np.arange(len(meta))
        y_train = meta.wer.to_numpy(dtype=float)
        importance_model = fold0[0]
        importance_X, importance_y = fold0[1], fold0[2]
        ctx['importance_source'] = 'validation speakers of cross-validation fold 0 (test-other unavailable)'
        if base_path is not None:
            print(f'Evaluating on {base_path}', flush=True)
            tdata, traw = load_test(base_path)
            thyp = hypothesis_features(traw)
            ty = pd.to_numeric(traw.wer).to_numpy(dtype=float)
            tspk = traw.speaker_id.to_numpy()
            if tdata is not None:
                ex.require_disjoint(meta, tdata.metadata)
            else:
                ex.require_disjoint(meta, traw[['audio_id', 'speaker_id']])
            tidx = np.arange(len(traw))
            xtr, xte, ref_cols, med = build_matrices(data, hyp, all_idx, tdata, thyp, tidx)
            preds, fitted = run_configs(xtr, y_train, xte, ref_cols)
            tmeta = pd.DataFrame({'audio_id': traw.audio_id, 'speaker_id': tspk, 'wer': ty})
            test = summarise(tmeta, preds, 'test')
            test_comp = compare(tmeta, preds, 'test', n_perm=10000)
            rows = []
            for config in CONFIG_ORDER:
                for model in MODELS:
                    if (model, config) in preds:
                        rows.append({'model': model, 'config': config,
                                     **practical_views(ty, preds[(model, config)], tspk)})
            tp = pd.DataFrame(rows)
            pred_table = tmeta[['audio_id', 'speaker_id']].copy()
            pred_table['actual_wer'] = ty
            for config in CONFIG_ORDER:
                pred_table[config] = lookup(preds, MODELS[0], config)
            pred_table.to_csv(out / 'test_predictions.csv.gz', index=False, float_format='%.6g',
                              compression={'method': 'gzip', 'mtime': 0})
            test.to_csv(out / 'test_metrics.csv', index=False)
            test_comp.to_csv(out / 'test_comparisons.csv', index=False)
            tp.to_csv(out / 'test_practical.csv', index=False)
            ctx.update(test=test, test_comp=test_comp, test_practical=tp)
            prim = preds[PRIMARY]
            fig_scatter(ty, prim, full_metrics(ty, prim, tspk), fig_dir)
            fig_triage(tp, fig_dir)
            importance_model = fitted[PRIMARY]
            cols = config_columns(ref_cols)['hypothesis_all']
            importance_X, importance_y = xte[cols], ty
            ctx['importance_source'] = 'test-other'

            # ----- transfer (exploratory) -----
            rows = []
            trained = fitted[PRIMARY]
            cols = config_columns(ref_cols)['hypothesis_all']
            med_const = float(np.median(y_train))
            for path in [base_path] + others:
                if path == base_path:
                    x, y = thyp, ty
                else:
                    o_raw = read_raw(path)
                    x = hypothesis_features(o_raw)
                    y = pd.to_numeric(o_raw.wer).to_numpy(dtype=float)
                x = impute_logprob(x, med)[cols]
                p = ex.predict_wer(trained, x)
                rows.append({'model_size': model_size(path), 'n_clips': len(y),
                             'mae': float(np.abs(y - p).mean()),
                             'median_baseline_mae': float(np.abs(y - med_const).mean()),
                             'pearson': safe_corr(pearsonr, y, p), 'mean_actual_wer': float(y.mean())})
            if others:
                ctx['transfer'] = pd.DataFrame(rows)
                ctx['transfer'].to_csv(out / 'transfer.csv', index=False)

        # ----- permutation importance -----
        from sklearn.inspection import permutation_importance
        result = permutation_importance(importance_model, importance_X, importance_y,
                                        scoring='neg_mean_absolute_error', n_repeats=5,
                                        random_state=SEED, n_jobs=1)
        imp = pd.DataFrame({'feature': importance_X.columns,
                            'importance_mae_increase': result.importances_mean,
                            'importance_std': result.importances_std,
                            'evaluated_on': ctx['importance_source']})
        imp.sort_values('importance_mae_increase', ascending=False).to_csv(
            out / 'permutation_importance.csv', index=False)
        fig_importance(imp, 'test-other' if base_path else 'CV fold 0', fig_dir)
        fig_mae(cv, ctx['test'], fig_dir)

    ctx['minutes'] = (time.time() - started) / 60
    ctx['command'] = 'python src/estimate_wer.py ' + ' '.join(sys.argv[1:] if argv is None else argv)
    write_summary(out / 'SUMMARY.md', ctx)
    print(f'Done in {ctx["minutes"]:.1f} minutes', flush=True)


if __name__ == '__main__':
    main()
