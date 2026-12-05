"""Question 4: are the same clips hard for Whisper tiny.en, base.en and small.en?

Reads the three test-other transcriptions (same clips, same decoding, FP32) and
compares error rates, clip-level agreement and whether a difficulty predictor
trained on base.en training transcripts transfers to the other model sizes.
Read-only with respect to its inputs; writes compact CSVs, figures and a summary.
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as _mpl
_mpl.rcParams['svg.hashsalt'] = 'cs506'  # stable SVG element ids, so reruns give identical files
import pandas as pd
from scipy.stats import pearsonr, spearmanr

import features
from experiments import make_model, predict_wer, regression_metrics, require_disjoint
from preprocess_data import add_phonemes, read_csv

ROOT = Path(__file__).resolve().parent.parent
MODELS = ('tiny.en', 'base.en', 'small.en')
SEED = 42
BOOTSTRAPS = 2000
COLORS = {'tiny.en': '#B85C38', 'base.en': '#176B87', 'small.en': '#477A59'}


def load_transcripts(release_dir, models=MODELS):
    """Return one frame per model, aligned on audio_id, after checking they cover the same clips."""
    frames = {}
    for model in models:
        path = Path(release_dir) / f'test-other_{model}_results.csv'
        frame = read_csv(path).set_index('audio_id').sort_index()
        for col in ('wer', 'word_errors', 'reference_words'):
            frame[col] = pd.to_numeric(frame[col])
        frames[model] = frame
    first = frames[models[0]]
    for model, frame in frames.items():
        if not frame.index.equals(first.index):
            raise ValueError(f'{model} covers different clips')
        if not (frame.reference_text == first.reference_text).all() or not (frame.speaker_id == first.speaker_id).all():
            raise ValueError(f'{model} has different references or speakers')
    return frames


def speaker_bootstrap(errors, words, speakers, n_boot=BOOTSTRAPS, seed=SEED):
    """Corpus WER with a 95% interval from resampling whole speakers."""
    table = pd.DataFrame({'e': errors, 'w': words, 's': speakers}).groupby('s')[['e', 'w']].sum()
    e, w = table.e.to_numpy(float), table.w.to_numpy(float)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(e), size=(n_boot, len(e)))
    draws = e[ids].sum(axis=1) / w[ids].sum(axis=1)
    return e.sum() / w.sum(), *np.quantile(draws, [.025, .975])


def worst_set(wer, share=0.10):
    """Top `share` of clips by WER; ties broken by audio_id so the set is deterministic."""
    ranked = wer.reset_index().sort_values(['wer', 'audio_id'], ascending=[False, True])
    return set(ranked.audio_id.iloc[:max(1, int(round(share * len(wer))))])


def error_summary(frames):
    rows = []
    speakers = frames[MODELS[0]].speaker_id
    for model, f in frames.items():
        corpus, low, high = speaker_bootstrap(f.word_errors, f.reference_words, speakers)
        rows.append({'model': model, 'clips': len(f), 'speakers': speakers.nunique(),
                     'corpus_wer': corpus, 'corpus_wer_ci_low': low, 'corpus_wer_ci_high': high,
                     'mean_clip_wer': f.wer.mean(), 'median_clip_wer': f.wer.median(),
                     'perfect_clips_share': (f.wer == 0).mean(),
                     'substitutions': int(f.substitutions.astype(int).sum()),
                     'deletions': int(f.deletions.astype(int).sum()),
                     'insertions': int(f.insertions.astype(int).sum())})
    return pd.DataFrame(rows)


def paired_reduction(frames, n_boot=BOOTSTRAPS, seed=SEED):
    """Relative corpus-WER reduction between model sizes on the same clips, paired by speaker."""
    speakers = frames[MODELS[0]].speaker_id
    words = frames[MODELS[0]].reference_words.groupby(speakers).sum().to_numpy(float)
    rows = []
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(words), size=(n_boot, len(words)))
    for a, b in [('tiny.en', 'base.en'), ('base.en', 'small.en'), ('tiny.en', 'small.en')]:
        ea = frames[a].word_errors.groupby(speakers).sum().to_numpy(float)
        eb = frames[b].word_errors.groupby(speakers).sum().to_numpy(float)
        draws = 1 - eb[ids].sum(axis=1) / ea[ids].sum(axis=1)
        rows.append({'from_model': a, 'to_model': b,
                     'relative_wer_reduction': 1 - eb.sum() / ea.sum(),
                     'ci_low': np.quantile(draws, .025), 'ci_high': np.quantile(draws, .975),
                     'speakers_improved': int((eb / words < ea / words).sum()),
                     'speakers': len(words)})
    return pd.DataFrame(rows)


def agreement(frames):
    """Pairwise clip-level and speaker-level agreement between model sizes."""
    rows = []
    speakers = frames[MODELS[0]].speaker_id
    for i, a in enumerate(MODELS):
        for b in MODELS[i + 1:]:
            wa, wb = frames[a].wer, frames[b].wer
            sa = wa.groupby(speakers).mean()
            sb = wb.groupby(speakers).mean()
            worst_a, worst_b = worst_set(wa), worst_set(wb)
            err_a, err_b = wa > 0, wb > 0
            rows.append({'model_a': a, 'model_b': b,
                         'clip_spearman': spearmanr(wa, wb).statistic,
                         'clip_pearson': pearsonr(wa, wb).statistic,
                         'speaker_spearman': spearmanr(sa, sb).statistic,
                         'worst10_overlap': len(worst_a & worst_b) / len(worst_a),
                         'worst10_overlap_chance': 0.10,
                         'p_b_error_given_a_error': (err_b & err_a).sum() / err_a.sum(),
                         'p_b_error': err_b.mean(),
                         'p_b_error_given_a_perfect': (err_b & ~err_a).sum() / (~err_a).sum()})
    return pd.DataFrame(rows)


def transfer(frames, train_processed):
    """Fit base.en's text-only difficulty model on training clips; score it on each model's test WER.

    Uses the 'text_coverage' reference features (length, rarity, dictionary coverage),
    fitted on all training clips. Exploratory: shows whether text difficulty learned from
    base.en errors tracks the errors of smaller and larger models on unseen speakers.
    """
    train = features.read_dataset(train_processed)
    state = features.fit_features(train, np.arange(len(train.fixed)))
    X_train = features.transform_features(train, np.arange(len(train.fixed)), state)
    columns = features.feature_columns(state)['text_coverage']
    model = make_model('hist_gradient_boosting').fit(X_train[columns], train.metadata.wer)
    base = frames['base.en'].reset_index()
    test = features.prepare_dataset(add_phonemes(base))
    require_disjoint(train.metadata, test.metadata)  # no test speaker or clip in training
    X_test = features.transform_features(test, np.arange(len(test.fixed)), state)
    predicted = pd.Series(predict_wer(model, X_test[columns]), index=test.metadata.audio_id)
    median = float(np.median(train.metadata.wer))
    rows = []
    for name, f in frames.items():
        actual = f.wer.loc[predicted.index]
        metrics = regression_metrics(actual, predicted)
        rows.append({'target_model': name, 'predictor': 'text_coverage HGB trained on base.en',
                     **metrics, 'median_baseline_mae': float(np.mean(np.abs(actual - median))),
                     'spearman': spearmanr(actual, predicted).statistic})
    return pd.DataFrame(rows), predicted


def plot_wer(summary, path):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    y = summary.corpus_wer * 100
    err = np.vstack([y - summary.corpus_wer_ci_low * 100, summary.corpus_wer_ci_high * 100 - y])
    ax.bar(summary.model, y, color=[COLORS[m] for m in summary.model], yerr=err, capsize=5)
    for x, v in zip(summary.model, y):
        ax.text(x, v / 2, f'{v:.1f}%', ha='center', va='center', fontsize=11, color='white', fontweight='bold')
    ax.set_ylabel('Corpus WER on test-other (%)')
    ax.set_title('Bigger Whisper models make fewer errors on the same clips', fontweight='bold')
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(0.01, 0.01, 'Same 2,939 test-other clips, FP32, same decoding. Bars: 95% bootstrap intervals over the 33 test speakers.',
             fontsize=8, color='#555')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, path)


def plot_agreement(frames, agree, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, (a, b) in zip(axes, [('tiny.en', 'base.en'), ('base.en', 'small.en')]):
        lim = 1.0  # log(1 + WER) = 1 is WER of about 172%; the few clips beyond it are pinned to the edge
        x, y = np.log1p(frames[a].wer).clip(upper=lim), np.log1p(frames[b].wer).clip(upper=lim)
        hb = ax.hexbin(x, y, gridsize=30, bins='log', cmap='Blues', mincnt=1, extent=(0, lim, 0, lim))
        ax.plot([0, lim], [0, lim], color='#555', lw=0.8, ls='--')
        ax.set_xlim(0, lim); ax.set_ylim(0, lim)
        rho = agree[(agree.model_a == a) & (agree.model_b == b)].clip_spearman.iloc[0]
        ax.set(xlabel=f'{a} clip WER, log(1 + WER)', ylabel=f'{b} clip WER, log(1 + WER)',
               title=f'{a} vs {b}: Spearman {rho:.2f}')
        ax.spines[['top', 'right']].set_visible(False)
        fig.colorbar(hb, ax=ax, label='Clips (log scale)')
    fig.suptitle('Clips that are hard for one model size tend to be hard for the others', fontweight='bold')
    fig.text(0.01, 0.005, 'Dashed line: equal WER. Clips with WER above about 172% are drawn at the edge.', fontsize=8, color='#555')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, path)


def save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.svg'):
        fig.savefig(path.with_suffix(suffix), dpi=200, bbox_inches='tight',
                    metadata={'Date': None} if suffix == '.svg' else None)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--release-dir', type=Path, default=ROOT / 'data/release')
    parser.add_argument('--train-processed', type=Path,
                        default=ROOT / 'data/processed/legacy/train-other-500_base.en_processed.csv.gz')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'results/cross_model')
    parser.add_argument('--figures-dir', type=Path, default=ROOT / 'results/figures')
    parser.add_argument('--skip-transfer', action='store_true')
    args = parser.parse_args(argv)
    started = time.perf_counter()
    frames = load_transcripts(args.release_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = error_summary(frames)
    agree = agreement(frames)
    reduction = paired_reduction(frames)
    reduction.to_csv(args.output_dir / 'paired_reduction.csv', index=False)
    summary.to_csv(args.output_dir / 'error_summary.csv', index=False)
    agree.to_csv(args.output_dir / 'agreement.csv', index=False)
    plot_wer(summary, args.figures_dir / 'cross_model_wer')
    plot_agreement(frames, agree, args.figures_dir / 'cross_model_agreement')
    result = {'clips': len(frames['base.en']), 'speakers': int(frames['base.en'].speaker_id.nunique())}
    if not args.skip_transfer:
        moved, _ = transfer(frames, args.train_processed)
        moved.to_csv(args.output_dir / 'difficulty_transfer.csv', index=False)
    result['seconds'] = round(time.perf_counter() - started, 1)
    (args.output_dir / 'run.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(summary.to_string(index=False))
    print(agree.to_string(index=False))
    print(reduction.to_string(index=False))
    if not args.skip_transfer:
        print(moved.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
