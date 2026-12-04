
import unittest
import sys

from pathlib import Path
from math import isclose

# Allow imports from the src directory.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from collect_data import calculate_errors, normalize_text
from collect_data import collect_data, RAW_DIR
from whisper.normalizers import EnglishTextNormalizer

from preprocess_data import extract_phonemes, add_phonemes
from preprocess_data import preprocess_data

import pandas as pd

class TestDataCollection(unittest.TestCase):

    def setUp(self):
        self.normalizer = EnglishTextNormalizer()

    def check_wer(self, reference, prediction, expected_wer,
                  expected_words, expected_errors):

        wer, words, errors = calculate_errors(
            reference, prediction, self.normalizer
        )

        self.assertTrue(isclose(wer, expected_wer))
        self.assertEqual(words, expected_words)
        self.assertEqual(errors, expected_errors)

    def test_perfect_transcription(self):
        self.check_wer("THE CAT SAT", "THE CAT SAT", 0, 3, 0)

    def test_substitution(self):
        self.check_wer("THE CAT SAT", "THE DOG SAT", 1/3, 3, 1)

    def test_deletion(self):
        self.check_wer("THE CAT SAT", "THE CAT", 1/3, 3, 1)

    def test_insertion(self):
        self.check_wer("THE CAT SAT", "THE BIG CAT SAT", 1/3, 3, 1)

    def test_wer_above_one(self):
        self.check_wer("CAT", "THE BIG DOG", 3, 1, 3)

    def test_empty_prediction(self):
        self.check_wer("CAT", "", 1, 1, 1)

    def test_hyphen_normalization(self):
        first = normalize_text("RE-LISTED", self.normalizer)
        second = normalize_text("RELISTED", self.normalizer)

        self.assertEqual(first, second)

    def test_number_normalization(self):
        first = normalize_text("FIFTEEN", self.normalizer)
        second = normalize_text("15", self.normalizer)

        self.assertEqual(first, second)

    def test_overwrite_protection(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "existing_data.csv"
            path.write_text("existing data")

            with self.assertRaises(FileExistsError):
                collect_data("train-other-500", "base.en", 1, path)

            self.assertEqual(path.read_text(), "existing data")


class TestPreprocessing(unittest.TestCase):

    def test_phoneme_extraction(self):
        result = extract_phonemes("THE CAT SAT")

        self.assertEqual(
            result["phonemes"],
            "DH AH K AE T S AE T"
        )
        self.assertEqual(result["num_phonemes"], 8)

    def test_word_boundaries(self):
        result = extract_phonemes("THE CAT SAT")

        self.assertEqual(
            result["word_phonemes"],
            "DH AH | K AE T | S AE T"
        )

    def test_stress_removal(self):
        result = extract_phonemes("CAT")

        self.assertEqual(result["phonemes"], "K AE T")

    def test_empty_transcript(self):
        result = extract_phonemes("")

        self.assertEqual(result["phonemes"], "")
        self.assertEqual(result["num_phonemes"], 0)

    def test_reference_only_extraction(self):
        df = pd.DataFrame({
            "reference_text": ["CAT", "CAT"],
            "predicted_text": ["DOG", "BIRD"],
            "wer": [1.0, 2.0]
        })

        processed = add_phonemes(df)

        self.assertEqual(
            processed["phonemes"].tolist(),
            ["K AE T", "K AE T"]
        )

        self.assertEqual(
            processed["wer"].tolist(),
            [1.0, 2.0]
        )

        # Confirm the original dataframe was not modified.
        self.assertNotIn("phonemes", df.columns)

    def test_preprocessing_overwrite_protection(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as directory:
            path = Path(directory) / "existing.csv"
            path.write_text("existing data")

            with self.assertRaises(FileExistsError):
                preprocess_data(path, path)

            self.assertEqual(
                path.read_text(),
                "existing data"
            )


from features import prepare_dataset, make_folds, fit_features, transform_features, feature_columns
import numpy as np


class TestFeatureEngineering(unittest.TestCase):
    def fixture(self):
        # Six speakers; two clips from speaker 1. Last clip has unique words.
        return pd.DataFrame({
            'audio_id': ['a','b','c','d','e','f','g'],
            'speaker_id': ['1','1','2','3','4','5','6'],
            'reference_text': ['CAT CAT','STREET','A','DOG','CAT','A','ZEBRA'],
            'word_phonemes': ['K AE T | K AE T','S T R IY T','AH','D AO G','K AE T','AH','Z IY B R AH'],
            'g2p_words': ['cat, cat','','','','','',''],
            'unresolved_words': ['']*7,
            'wer': [0,0.5,0,0,1,0,2],
            'predicted_text': ['ignored']*7,
        })

    def test_text_and_phonetic_features(self):
        data = prepare_dataset(self.fixture())
        row = data.fixed.iloc[0]
        self.assertEqual(row.num_words, 2)
        self.assertEqual(row.lexical_diversity, 0.5)
        self.assertEqual(row.g2p_word_ratio, 1)
        self.assertEqual(row.phonemes_per_word, 3)
        self.assertAlmostEqual(row.vowel_ratio, 1/3)
        self.assertEqual(data.fixed.iloc[1].max_cluster_length, 3)
        self.assertEqual(data.bigrams[0], {'K_AE': 2, 'AE_T': 2})
        self.assertEqual(data.fixed.iloc[2].bigram_entropy, 0)

    def test_grouped_folds_reproducible(self):
        df = self.fixture()
        a = make_folds(prepare_dataset(df))
        b = make_folds(prepare_dataset(df.sample(frac=1, random_state=1)))
        pd.testing.assert_frame_equal(a, b)
        self.assertEqual(a.fold.nunique(), 5)
        self.assertEqual(a.groupby('speaker_id').fold.nunique().max(), 1)
        self.assertEqual(len(a), len(df))

    def test_fit_excludes_validation_tokens(self):
        data = prepare_dataset(self.fixture())
        state = fit_features(data, np.arange(6))
        self.assertNotIn('zebra', state['word_counts'])
        self.assertNotIn('Z_IY', state['bigram_counts'])
        self.assertNotIn('Z_IY', state['top_bigrams'])
        train = transform_features(data, np.arange(6), state)
        val = transform_features(data, [6], state)
        self.assertEqual(train.columns.tolist(), val.columns.tolist())
        self.assertEqual(val.iloc[0].rare_word_ratio, 1)
        self.assertTrue(np.isfinite(val.to_numpy()).all())
        self.assertEqual(val.iloc[0].mean_word_surprisal, np.log2(state['word_total'] + len(state['word_counts']) + 1))
        self.assertEqual(state['top_bigrams'][:2], ['AE_T','K_AE'])

    def test_target_and_prediction_do_not_affect_features(self):
        df = self.fixture()
        a = prepare_dataset(df)
        df['wer'] = 33
        df['predicted_text'] = 'different prediction'
        b = prepare_dataset(df)
        sa, sb = fit_features(a, [0,1,2,3,4,5]), fit_features(b, [0,1,2,3,4,5])
        self.assertEqual(sa, sb)
        pd.testing.assert_frame_equal(transform_features(a, [6], sa), transform_features(b, [6], sb))
        for columns in feature_columns(sa).values():
            self.assertFalse(set(columns) & {'wer','speaker_id','audio_id','predicted_text'})

    def test_reject_misaligned_or_unresolved_pronunciation(self):
        df = self.fixture()
        df.loc[0, 'word_phonemes'] = 'K AE T'
        with self.assertRaises(ValueError):
            prepare_dataset(df)
        df = self.fixture()
        df.loc[0, 'unresolved_words'] = 'cat'
        with self.assertRaises(ValueError):
            prepare_dataset(df)

    def test_no_bigram_clip_is_finite(self):
        data = prepare_dataset(self.fixture())
        state = fit_features(data, [0,1,3,4,6])
        row = transform_features(data, [2], state).iloc[0]
        self.assertEqual(row.mean_bigram_surprisal, 0)
        self.assertTrue(np.isfinite(row.to_numpy()).all())
        self.assertTrue((row[[c for c in row.index if c.startswith('bi_')]] == 0).all())

    def test_invalid_fit_indices(self):
        data = prepare_dataset(self.fixture())
        for indices in [[], [-1], [0,0], [100]]:
            with self.assertRaises(ValueError):
                fit_features(data, indices)


if __name__ == "__main__":
    unittest.main()
