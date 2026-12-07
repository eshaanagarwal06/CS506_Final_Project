"""Redraw the report figures from the committed result tables. Fits nothing and takes seconds.

The analysis scripts draw the same figures at the end of a full run; this script lets the charts be
restyled or checked without rerunning the analyses.
"""
import argparse
from pathlib import Path

import pandas as pd

import cross_model
import estimate_wer
import report_figures
import word_errors

ROOT = Path(__file__).resolve().parent.parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=ROOT / 'results')
    parser.add_argument('--release-dir', type=Path, default=ROOT / 'data/release')
    args = parser.parse_args(argv)
    res, figs = args.results, args.results / 'figures'

    report_figures.plot(pd.read_csv(res / 'summary_clip_prediction.csv'), figs / 'summary_clip_prediction')

    freq = pd.read_csv(res / 'words/error_by_frequency.csv', dtype={'label': str})
    word_errors.fig_frequency(freq, figs, freq.errors.sum() / freq.n.sum())
    word_errors.fig_forest(pd.read_csv(res / 'words/logit_odds_ratios.csv'), figs)
    word_errors.fig_similarity(pd.read_csv(res / 'words/consonant_similarity_vs_chance.csv'), figs)

    estimate_wer.fig_triage(pd.read_csv(res / 'estimation/test_practical.csv'), figs)

    cross_model.plot_wer(pd.read_csv(res / 'cross_model/error_summary.csv'), figs / 'cross_model_wer')
    frames = cross_model.load_transcripts(args.release_dir)
    cross_model.plot_agreement(frames, pd.read_csv(res / 'cross_model/agreement.csv'), figs / 'cross_model_agreement')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
