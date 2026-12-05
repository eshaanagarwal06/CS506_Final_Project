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


SIZES = {'tiny.en': '39 million', 'base.en': '74 million', 'small.en': '244 million'}


def plot_wer(summary, path):
    import chart_style as cs
    fig, ax = cs.canvas(7.4, 5.0, left=0.55, right=0.3, top=1.15, bottom=1.35)
    x = np.arange(len(summary))
    y = summary.corpus_wer.to_numpy() * 100
    lo, hi = summary.corpus_wer_ci_low.to_numpy() * 100, summary.corpus_wer_ci_high.to_numpy() * 100
    ax.bar(x, y, width=0.55, color=cs.BLUE, zorder=2)
    for xi, v, l, h in zip(x, y, lo, hi):
        ax.plot([xi, xi], [l, h], color=cs.INK, lw=0.9, zorder=3)
        ax.plot([xi - 0.05, xi + 0.05, None, xi - 0.05, xi + 0.05], [l, l, None, h, h], color=cs.INK, lw=0.9, zorder=3)
        ax.text(xi + 0.32, v, f'{v:.1f}%', fontsize=11, fontweight='bold', color=cs.INK, va='center')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{m.replace(".en", "")}\n{SIZES.get(m, "")} parameters' for m in summary.model], fontsize=9.5)
    top = int(np.ceil(hi.max() / 5) * 5)
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, top + 1, 5))
    ax.set_yticklabels([f'{t}%' for t in range(0, top + 1, 5)])
    ax.set_xlim(-0.5, len(x) - 0.3)
    cs.grid(ax, 'y')
    ax.axhline(0, color=cs.BASELINE, lw=1)
    cuts = 1 - y[1:] / y[:-1]
    title = (f'Each step up in model size cuts the mistakes by {cuts.min():.0%} to {cuts.max():.0%}' if len(cuts) > 1
             else 'Bigger Whisper models make fewer mistakes')
    cs.header(fig, title,
              'Share of words Whisper got wrong (word error rate), same test clips for every model')
    n = int(summary.clips.iloc[0]) if 'clips' in summary else 0
    k = int(summary.speakers.iloc[0]) if 'speakers' in summary else 0
    cs.footer(fig, f'Source: {n:,} LibriSpeech test-other clips from {k} speakers; English-only Whisper models with the same '
                   'decoding settings (full precision).\nParameters are the numbers a model learns in training. '
                   'Black lines: 95% intervals from resampling speakers.')
    cs.save(fig, path)
def plot_agreement(frames, agree, path):
    import chart_style as cs
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    pairs = [('tiny.en', 'base.en'), ('base.en', 'small.en')]
    fig, axes = cs.canvas(9.6, 5.6, left=0.75, right=0.35, top=1.3, bottom=1.15, ncols=2, gap=0.9)
    cmap = LinearSegmentedColormap.from_list('ink', ['#DCE8F1', cs.BLUE, '#00314D'])
    lim = 1.0  # log(1 + WER) = 1 is WER of about 172%; the few clips beyond it sit on the edge
    stretch = lambda v: np.log1p(np.asarray(v, dtype=float))
    ticks = [0, 0.25, 0.5, 1.0, 1.5]
    counts = []
    for ax, (a, b) in zip(axes, pairs):
        xa, yb = stretch(frames[a].wer).clip(max=lim), stretch(frames[b].wer).clip(max=lim)
        hb = ax.hexbin(xa, yb, gridsize=28, cmap=cmap, mincnt=1, extent=(0, lim, 0, lim), linewidths=0.2,
                       edgecolors='white', norm=LogNorm(vmin=1, vmax=1000))
        counts.append(hb)
        ax.plot([0, lim], [0, lim], color=cs.INK, lw=0.8, ls=(0, (3, 2)))
        ax.text(0.86, 0.9, 'same error\nrate for both', fontsize=8, color=cs.INK, ha='right', va='center')
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
        ax.set_aspect('equal')
        ax.set_xticks(stretch(ticks))
        ax.set_xticklabels([f'{t:.0%}' for t in ticks])
        ax.set_yticks(stretch(ticks))
        ax.set_yticklabels([f'{t:.0%}' for t in ticks])
        cs.grid(ax, 'both')
        an, bn = a.replace('.en', ''), b.replace('.en', '')
        ax.set_xlabel(f'Error rate with {an}', fontsize=9.5, color=cs.INK)
        ax.set_ylabel(f'Error rate with {bn}', fontsize=9.5, color=cs.INK)
        row = agree[(agree.model_a == a) & (agree.model_b == b)].iloc[0]
        ax.text(0, 1.1, f'{an} against {bn}', transform=ax.transAxes, fontsize=11, fontweight='bold', color=cs.INK)
        ax.text(0, 1.03, f'{row.worst10_overlap:.0%} of the 10% hardest clips are shared (10% by chance)',
                transform=ax.transAxes, fontsize=8.8, color=cs.TEXT)
    cs.header(fig, 'A clip that is hard for one model size is usually hard for the others',
              "Each cell is a group of clips, placed by its error rate under two model sizes. Darker cells hold more clips.")
    rho = ', '.join(f'{r.model_a.replace(".en", "")}/{r.model_b.replace(".en", "")} {r.clip_spearman:.2f}'
                    for _, r in agree.iterrows())
    cs.footer(fig, f'Source: the same {len(frames[pairs[0][0]]):,} LibriSpeech test-other clips under each model. Axes are '
                   'stretched (log of 1 + error rate) so low rates are visible; clips above\n170% sit on the edge. '
                   f'Rank agreement (Spearman, 1 = same order, 0 = unrelated): {rho}. Colour runs from 1 to 1,000+ clips per cell.')
    cs.save(fig, path)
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
