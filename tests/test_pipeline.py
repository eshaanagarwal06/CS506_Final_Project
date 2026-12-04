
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


if __name__ == "__main__":
    unittest.main()
