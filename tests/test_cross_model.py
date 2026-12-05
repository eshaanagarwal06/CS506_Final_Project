import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import cross_model


def fake_release(directory, wers):
    """Write one test-other CSV per model; wers maps model -> list of (errors, words)."""
    for model, rows in wers.items():
        frame = pd.DataFrame({
            'audio_id': [f'{s}-1-{i}' for i, s in enumerate(['a', 'a', 'b', 'b'])],
            'speaker_id': ['a', 'a', 'b', 'b'], 'chapter_id': '1',
            'reference_text': ['ONE TWO', 'THREE FOUR', 'FIVE SIX', 'SEVEN EIGHT'],
            'predicted_text': 'x', 'avg_logprob': -0.2, 'audio_seconds': 1.0, 'processing_seconds': 0.1,
            'word_errors': [e for e, _ in rows], 'reference_words': [w for _, w in rows],
            'substitutions': [e for e, _ in rows], 'deletions': 0, 'insertions': 0})
        frame['wer'] = frame.word_errors / frame.reference_words
        frame.to_csv(Path(directory) / f'test-other_{model}_results.csv', index=False)


class TestCrossModel(unittest.TestCase):
    def test_corpus_wer_and_interval(self):
        wer, low, high = cross_model.speaker_bootstrap([1, 1, 0, 0], [2, 2, 2, 2], ['a', 'a', 'b', 'b'], n_boot=500)
        self.assertAlmostEqual(wer, 2 / 8)
        self.assertLessEqual(low, wer)
        self.assertGreaterEqual(high, wer)

    def test_worst_set_breaks_ties_by_id(self):
        wer = pd.Series([0.5, 0.5, 0.1, 0.0], index=pd.Index(['b', 'a', 'c', 'd'], name='audio_id'), name='wer')
        self.assertEqual(cross_model.worst_set(wer, share=0.25), {'a'})

    def test_paired_reduction_and_agreement(self):
        with TemporaryDirectory() as tmp:
            fake_release(tmp, {'tiny.en': [(2, 2), (1, 2), (2, 2), (0, 2)],
                               'base.en': [(1, 2), (1, 2), (1, 2), (0, 2)],
                               'small.en': [(1, 2), (0, 2), (0, 2), (0, 2)]})
            frames = cross_model.load_transcripts(tmp)
            reduction = cross_model.paired_reduction(frames, n_boot=200).set_index(['from_model', 'to_model'])
            self.assertAlmostEqual(reduction.loc[('tiny.en', 'base.en'), 'relative_wer_reduction'], 1 - 3 / 5)
            self.assertEqual(reduction.loc[('base.en', 'small.en'), 'speakers_improved'], 2)
            agree = cross_model.agreement(frames)
            self.assertEqual(len(agree), 3)
            self.assertTrue(np.isfinite(agree.clip_spearman).all())

    def test_mismatched_clips_rejected(self):
        with TemporaryDirectory() as tmp:
            rows = [(1, 2)] * 4
            fake_release(tmp, {'tiny.en': rows, 'base.en': rows, 'small.en': rows})
            path = Path(tmp) / 'test-other_small.en_results.csv'
            frame = pd.read_csv(path)
            frame.loc[0, 'reference_text'] = 'DIFFERENT'
            frame.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'different references'):
                cross_model.load_transcripts(tmp)


if __name__ == '__main__':
    unittest.main()
