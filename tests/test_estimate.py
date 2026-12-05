import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import estimate_wer as ew  # noqa: E402


def simple_normalize(text):
    return ' '.join(text.lower().replace(',', ' ').replace('.', ' ').split())


def toy_frame():
    return pd.DataFrame({
        'audio_id': ['a-1-0', 'a-1-1', 'b-2-0', 'b-2-1'],
        'speaker_id': ['a', 'a', 'b', 'b'],
        'reference_text': ['THE CAT SAT', 'HELLO THERE', 'ONE TWO THREE', 'GOODBYE'],
        'predicted_text': ['the cat sat', 'hello hello hello hello', '', 'good bye 25'],
        'wer': [0.0, 0.5, 1.0, 0.25],
        'word_errors': [0, 1, 3, 1],
        'reference_words': [3, 2, 3, 1],
        'avg_logprob': [-0.2, -0.4, np.nan, -0.9],
        'audio_seconds': [2.0, 2.0, 3.0, 1.5],
        'processing_seconds': [0.1, 0.2, 0.3, 0.4],
    })


class TestHypothesisFeatures(unittest.TestCase):
    def feats(self, df):
        return ew.hypothesis_features(df, normalize=simple_normalize)

    def test_reference_columns_do_not_change_features(self):
        df = toy_frame()
        base = self.feats(df)
        changed = df.copy()
        changed['reference_text'] = ['X Y Z W V', 'Q', 'R S', 'T U V']
        changed['wer'] = [9.0, 8.0, 7.0, 6.0]
        changed['word_errors'] = 5
        changed['reference_words'] = 99
        changed['processing_seconds'] = 123.0
        pd.testing.assert_frame_equal(base, self.feats(changed))

    def test_features_work_without_reference_columns(self):
        df = toy_frame()[ew.HYP_INPUT_COLUMNS]
        self.assertEqual(len(self.feats(df)), 4)

    def test_no_reference_name_in_feature_columns(self):
        banned = ('wer', 'reference', 'errors', 'processing')
        for name in self.feats(toy_frame()).columns:
            self.assertFalse(any(b in name for b in banned), name)

    def test_basic_values_and_empty_flag(self):
        f = self.feats(toy_frame())
        self.assertEqual(f.loc[0, 'n_hyp_words'], 3)
        self.assertAlmostEqual(f.loc[0, 'words_per_second'], 1.5)
        self.assertEqual(f.loc[2, 'hyp_empty'], 1.0)
        self.assertEqual(f.loc[2, 'n_hyp_words'], 0)
        self.assertEqual(f.loc[3, 'hyp_share_digit'], 1 / 3)

    def test_repetition_features(self):
        f = self.feats(toy_frame())
        self.assertEqual(f.loc[1, 'hyp_max_trigram_repeat'], 2)
        self.assertAlmostEqual(f.loc[1, 'hyp_share_repeated_words'], 0.75)
        self.assertEqual(f.loc[0, 'hyp_max_trigram_repeat'], 1)
        self.assertEqual(f.loc[0, 'hyp_share_repeated_words'], 0.0)


class TestToyStrings(unittest.TestCase):
    def test_compression_ratio(self):
        self.assertGreater(ew.compression_ratio('la ' * 100), 2.4)
        self.assertLess(ew.compression_ratio('the quick brown fox jumps over a lazy dog'), 2.4)
        self.assertEqual(ew.compression_ratio(''), 1.0)

    def test_max_trigram_repeat(self):
        self.assertEqual(ew.max_trigram_repeat('a b c a b c a b c'.split()), 3)
        self.assertEqual(ew.max_trigram_repeat(['a', 'b']), 0)

    def test_share_repeated(self):
        self.assertEqual(ew.share_repeated_words([]), 0.0)
        self.assertEqual(ew.share_repeated_words('a a a a'.split()), 0.75)


class TestMissingLogprob(unittest.TestCase):
    def test_flag_and_imputation(self):
        f = ew.hypothesis_features(toy_frame(), normalize=simple_normalize)
        self.assertTrue(np.isnan(f.loc[2, 'avg_logprob']))
        self.assertEqual(f.loc[2, 'logprob_missing'], 1.0)
        self.assertEqual(f.loc[0, 'logprob_missing'], 0.0)
        med = ew.logprob_median(f.iloc[[0, 1]])
        self.assertAlmostEqual(med, -0.3)
        filled = ew.impute_logprob(f, med)
        self.assertAlmostEqual(filled.loc[2, 'avg_logprob'], -0.3)
        self.assertEqual(filled.loc[2, 'logprob_missing'], 1.0)
        self.assertTrue(np.isnan(f.loc[2, 'avg_logprob']))  # input untouched

    def test_median_from_training_rows_only(self):
        f = ew.hypothesis_features(toy_frame(), normalize=simple_normalize)
        self.assertNotEqual(ew.logprob_median(f.iloc[[0]]), ew.logprob_median(f.iloc[[3]]))

    def test_bad_audio_seconds_rejected(self):
        df = toy_frame()
        df.loc[0, 'audio_seconds'] = 0
        with self.assertRaises(ValueError):
            ew.hypothesis_features(df, normalize=simple_normalize)


class TestAlignment(unittest.TestCase):
    def metadata(self):
        return pd.DataFrame({'audio_id': ['a-1-0', 'a-1-1', 'b-2-0', 'b-2-1'],
                             'speaker_id': ['a', 'a', 'b', 'b'],
                             'wer': [0.0, 0.5, 1.0, 0.25]})

    def test_raw_reordered_by_audio_id(self):
        raw = toy_frame().iloc[::-1].reset_index(drop=True)
        aligned = ew.align_raw(raw, self.metadata())
        self.assertEqual(list(aligned.audio_id), list(self.metadata().audio_id))
        self.assertEqual(list(aligned.predicted_text), list(toy_frame().predicted_text))

    def test_missing_clip_rejected(self):
        with self.assertRaises(ValueError):
            ew.align_raw(toy_frame().iloc[:3], self.metadata())

    def test_wer_mismatch_rejected(self):
        raw = toy_frame()
        raw.loc[0, 'wer'] = 0.9
        with self.assertRaises(ValueError):
            ew.align_raw(raw, self.metadata())

    def test_keep_speakers_keeps_whole_speakers(self):
        df = pd.DataFrame({'speaker_id': np.repeat(list('abcdefgh'), 3), 'x': range(24)})
        kept = ew.keep_speakers(df, 5)
        self.assertEqual(kept.speaker_id.nunique(), 5)
        self.assertTrue((kept.groupby('speaker_id').size() == 3).all())


class TestMetrics(unittest.TestCase):
    def test_triage_perfect_and_random(self):
        a = np.arange(100, dtype=float)
        self.assertEqual(ew.triage_precision(a, a), 1.0)
        self.assertEqual(ew.triage_precision(a, -a), 0.0)

    def test_config_columns_exclude_reference_for_hypothesis(self):
        cols = ew.config_columns(['num_words'])
        self.assertNotIn('num_words', cols['hypothesis_all'])
        self.assertIn('num_words', cols['upper_bound'])
        self.assertNotIn('avg_logprob', cols['hypothesis_text'])


if __name__ == '__main__':
    unittest.main()
