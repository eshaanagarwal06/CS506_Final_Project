"""Headline figure for the report: how well each kind of information predicts a clip's WER.

Combines the frozen sentence-level models (Q1, results/experiments/<run>/test_predictions.csv.gz)
with the reference-free estimators (Q3, results/estimation/test_predictions.csv.gz). Every bar is
the MAE on the same 2,939 test-other clips scored by base.en, with a 95% interval from resampling
the 33 test speakers. Read-only: fits nothing.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import matplotlib as _mpl
_mpl.rcParams['svg.hashsalt'] = 'cs506'  # stable SVG element ids, so reruns give identical files
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
BOOTSTRAPS = 5000
GREY, BLUE, ORANGE, GREEN, LIGHT_GREEN, PURPLE = '#8C8C8C', '#176B87', '#B85C38', '#477A59', '#8DB596', '#7957A8'

# (label, source, column or (model, feature_config), colour)
BARS = [
    ('Guess the training median', 'q1', ('median', 'constant'), GREY),
    ('Correct transcript: length and word rarity', 'q1', ('hist_gradient_boosting', 'text'), BLUE),
    ('  + share of words missing from the dictionary', 'q1', ('hist_gradient_boosting', 'text_coverage'), BLUE),
    ('  + phonetic features (sounds, sound pairs, clusters)', 'q1', ('hist_gradient_boosting', 'all'), ORANGE),
    ("Whisper's confidence and clip length only (no reference)", 'q3', 'confidence_only', LIGHT_GREEN),
    ("Whisper's output text, confidence and clip length (no reference)", 'q3', 'hypothesis_all', GREEN),
    ("Whisper's output plus the correct-transcript features", 'q3', 'upper_bound', PURPLE),
]


def load(q1_path, q3_path):
    q1 = pd.read_csv(q1_path, dtype={'audio_id': str, 'speaker_id': str})
    q3 = pd.read_csv(q3_path, dtype={'audio_id': str, 'speaker_id': str}).set_index('audio_id').sort_index()
    actual = q3.actual_wer
    columns = {}
    for label, source, key, _ in BARS:
        if source == 'q1':
            rows = q1[(q1.model == key[0]) & (q1.feature_config == key[1])].set_index('audio_id').sort_index()
            if not rows.index.equals(q3.index) or not np.allclose(rows.actual_wer, actual):
                raise ValueError(f'Q1 and Q3 test sets differ for {key}')
            columns[label] = rows.predicted_wer
        else:
            columns[label] = q3[key]
    return pd.DataFrame(columns), actual, q3.speaker_id


def speaker_mae_intervals(predictions, actual, speakers, n_boot=BOOTSTRAPS, seed=SEED):
    """Clip-weighted MAE per column with a 95% interval over resampled speakers (same draws for all)."""
    errors = predictions.sub(actual, axis=0).abs()
    sums = errors.groupby(speakers).sum()
    counts = errors.groupby(speakers).size().to_numpy(float)
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, len(counts), size=(n_boot, len(counts)))
    out = []
    for column in predictions:
        s = sums[column].to_numpy(float)
        draws = s[ids].sum(axis=1) / counts[ids].sum(axis=1)
        out.append({'predictor': column, 'mae': s.sum() / counts.sum(),
                    'ci_low': np.quantile(draws, .025), 'ci_high': np.quantile(draws, .975)})
    table = pd.DataFrame(out)
    table['better_than_median'] = 1 - table.mae / table.mae.iloc[0]
    return table


def plot(table, path):
    fig, ax = plt.subplots(figsize=(10, 5.2))
    y = np.arange(len(table))[::-1]
    colours = [c for *_, c in BARS]
    ax.barh(y, table.mae, color=colours, height=0.62)
    ax.errorbar(table.mae, y, xerr=[table.mae - table.ci_low, table.ci_high - table.mae],
                fmt='none', ecolor='#222', capsize=3, lw=1)
    for yi, (_, r) in zip(y, table.iterrows()):
        note = 'the bar to beat' if r.name == 0 else f'{r.better_than_median:.0%} better than the median'
        ax.text(r.ci_high + 0.002, yi, f'{r.mae:.3f}  ({note})', va='center', fontsize=9)
    ax.set_yticks(y, table.predictor)
    ax.set_xlim(0, table.ci_high.max() * 1.45)
    ax.set_xlabel("Average miss when predicting a clip's WER (MAE; 0.10 means off by 10 WER points). Lower is better.")
    fig.suptitle("Whisper's own confidence predicts its errors better than the correct transcript does,\n"
                 'and phonetic features add nothing', fontweight='bold', x=0.01, ha='left')
    ax.spines[['top', 'right']].set_visible(False)
    fig.text(0.01, 0.01, 'Independent test: 2,939 LibriSpeech test-other clips, 33 unseen speakers, Whisper base.en. '
             'Gradient boosting fitted once on 148,688 training clips.\n'
             'Bars: 95% intervals from resampling speakers. They overlap because every predictor struggles on the same hard '
             'speakers; paired tests on the same clips decide the differences.',
             fontsize=7.5, color='#555')
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ('.png', '.svg'):
        fig.savefig(path.with_suffix(suffix), dpi=200, bbox_inches='tight',
                    metadata={'Date': None} if suffix == '.svg' else None)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--q1-predictions', type=Path, default=ROOT / 'results/experiments/study_v1/test_predictions.csv.gz')
    parser.add_argument('--q3-predictions', type=Path, default=ROOT / 'results/estimation/test_predictions.csv.gz')
    parser.add_argument('--output', type=Path, default=ROOT / 'results/figures/summary_clip_prediction')
    parser.add_argument('--table', type=Path, default=ROOT / 'results/summary_clip_prediction.csv')
    args = parser.parse_args(argv)
    predictions, actual, speakers = load(args.q1_predictions, args.q3_predictions)
    table = speaker_mae_intervals(predictions, actual, speakers)
    table.to_csv(args.table, index=False)
    plot(table, args.output)
    print(table.to_string(index=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
