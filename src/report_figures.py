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


# Plain-language rows for the chart, grouped by what information they use. Indexes refer to BARS.
GROUPS = [
    ('Starting point', [(0, 'Guess the same typical value for every clip', 'CONTEXT')]),
    ('Using the correct transcript', [
        (1, 'Length of the sentence and how rare its words are', 'BLUE'),
        (2, '+ share of words missing from the pronunciation dictionary', 'BLUE'),
        (3, '+ the sounds in the sentence (phonetic features)', 'BLUE')]),
    ('Using only what Whisper produced, no transcript needed', [
        (4, "Whisper's confidence and the clip's length", 'RED'),
        (5, '+ the words Whisper wrote', 'RED')]),
    ('Using both', [(6, "Whisper's output plus the transcript measures", 'TEXT')]),
]


def plot(table, path):
    import chart_style as cs
    fig, ax = cs.canvas(8.2, 6.4, left=0.15, right=1.7, top=1.05, bottom=0.95)
    mae = table.mae.to_numpy() * 100
    lo, hi = table.ci_low.to_numpy() * 100, table.ci_high.to_numpy() * 100
    base = mae[0]
    y = 0.0
    for heading, rows in GROUPS:
        ax.text(0, y, heading.upper(), fontsize=8, fontweight='bold', color=cs.MUTED, va='bottom')
        y -= 0.62
        for i, label, colour in rows:
            if i >= len(table):
                continue
            ax.text(0, y + 0.28, label, fontsize=9.5, color=cs.INK, va='bottom')
            ax.barh(y, mae[i], height=0.36, color=getattr(cs, colour), zorder=2)
            ax.plot([lo[i], hi[i]], [y, y], color=cs.INK, lw=0.9, zorder=3, solid_capstyle='butt')
            ax.plot([lo[i]] * 2 + [None] + [hi[i]] * 2, [y - 0.07, y + 0.07, None, y - 0.07, y + 0.07],
                    color=cs.INK, lw=0.9, zorder=3)
            note = '' if i == 0 else f'   {1 - mae[i] / base:.0%} smaller miss than guessing'
            ax.text(hi[i] + 0.25, y, f'{mae[i]:.1f}', fontsize=10, fontweight='bold', color=cs.INK, va='center')
            ax.text(hi[i] + 1.05, y, note, fontsize=8.5, color=cs.MUTED, va='center')
            y -= 0.95
        y -= 0.15
    ax.set_ylim(y + 0.4, 0.35)
    ax.set_xlim(0, base * 1.32)
    ax.set_yticks([])
    ax.set_xticks(range(0, int(base * 1.32) + 1, 2))
    ax.set_xticklabels([f'{t}' for t in range(0, int(base * 1.32) + 1, 2)])
    cs.grid(ax, 'x')
    ax.axvline(0, color=cs.BASELINE, lw=0.8)
    ax.set_xlabel('percentage points off, on average', fontsize=8.5, color=cs.MUTED, loc='left')
    cs.header(fig, "Whisper's own confidence is a better guide to its mistakes than the transcript",
              "How far off a prediction of each clip's word error rate is, on average. Shorter bars are better.",
              'Example: a clip with 20% of its words wrong that is predicted at 30% is 10 points off.')
    cs.footer(fig, 'Source: 2,939 LibriSpeech test-other clips from 33 speakers no model saw in training; Whisper base.en. '
                   'Gradient boosting fitted once\non 148,688 training clips. Black lines: 95% intervals from resampling '
                   'speakers. They overlap because every method struggles on the same hard\nspeakers; paired tests on '
                   'the same clips decide the differences (see the report).')
    cs.save(fig, path)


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
