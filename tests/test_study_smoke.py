"""End-to-end smoke tests for the study scripts, plus checks of logic the results rest on.

Every smoke test writes a tiny synthetic dataset with the real CSV layout into a
temporary directory, runs the script's main(argv) with all outputs redirected into
that directory, and checks the output files. Nothing is written under results/ or data/.
"""
import contextlib
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import matplotlib

matplotlib.use('Agg')
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))

import collect_data  # noqa: E402
import cross_model  # noqa: E402
import estimate_wer as ew  # noqa: E402
import features as ft  # noqa: E402
import preprocess_data  # noqa: E402
import report_figures  # noqa: E402
import word_cross_model  # noqa: E402
import word_errors as we  # noqa: E402

RAW_TRAIN_COLUMNS = collect_data.RAW_COLUMNS[:11]
RAW_TEST_COLUMNS = collect_data.RAW_COLUMNS

# Uppercase LibriSpeech-style sentences. They include homophones (TWO TO TOO, RIGHT WRITE,
# THEIR THERE), words with several pronunciations (THE, READ, EITHER) and words that are
# not in the CMU dictionary (BLUNDERBUSS, MIZZENMAST, GORSE, SNORKELLING) so g2p is used.
SENTENCES = [
    'THE KNIGHT RODE THROUGH THE DARK FOREST AT NIGHT',
    'THEY WENT TO THE MARKET TO BUY TWO LOAVES TOO',
    'IT IS RIGHT TO WRITE A LETTER TO YOUR MOTHER',
    'THERE IS A BLUNDERBUSS ON THEIR OLD WOODEN TABLE',
    'I READ THE BOOK AND EITHER LOVED OR HATED IT',
    'THE SAILOR CLIMBED THE MIZZENMAST IN THE STORM',
    'SHE WALKED ACROSS THE GORSE COVERED HILL SLOWLY',
    'WE WERE SNORKELLING NEAR THE OLD STONE HARBOUR',
    'A SMALL WHITE CAT SAT ON THE WARM WINDOW SILL',
    'THE KING CALLED FOR HIS BEST HORSE AND HIS SWORD',
    'NOBODY KNEW WHERE THE STRANGE TRAVELLER HAD COME FROM',
    'THE RIVER WAS COLD AND THE BRIDGE WAS VERY OLD',
    'HE LOOKED AT THE SKY AND SAID NOTHING MORE TO HER',
    'MY FATHER TAUGHT ME TO SAIL BEFORE I COULD READ',
    'THE LAMP BURNED LOW AND THE ROOM GREW QUIET AND DARK',
    'ALL THE CHILDREN RAN DOWN TO THE SEA IN THE MORNING',
]
SUBSTITUTES = ['THEN', 'WAS', 'BAT', 'CUT', 'AND', 'DOG', 'NIGHT', 'RITE', 'SEA', 'SEE', 'COLD', 'CALLED']


def quiet(function, *args, **kwargs):
    """Run a script entry point without its progress printing."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def skip_density_figure():
    """fig_density only plots cells of at least 500 words and crashes on a log axis when there are
    none (src/word_errors.py lines 505-507 and 521), so tiny inputs cannot draw it. The table is
    still written before the figure call; the figure itself is covered by TestDensityFigure."""
    return mock.patch.object(we, 'fig_density', lambda dens, fig_dir: None)


def normalizer():
    return we.load_normalizer()


def corrupt(sentence, rng, rate):
    """Hypothesis text: each word is kept, substituted or dropped; sometimes one is inserted."""
    out = []
    for word in sentence.split():
        draw = rng.random()
        if draw < rate * 0.6:
            out.append(str(rng.choice(SUBSTITUTES)))
        elif draw < rate:
            continue
        else:
            out.append(word)
    if rng.random() < rate * 0.5:
        out.insert(int(rng.integers(0, len(out) + 1)), 'UM')
    return ' '.join(out).lower()


def make_raw(speakers, clips_per_speaker, seed, rate=0.25, breakdown=True, sentences=None,
             sentence_offset=0, missing_logprob_every=None):
    """Raw collector CSV rows with WER and counts computed exactly as the real collector does."""
    rng = np.random.default_rng(seed)
    norm = normalizer()
    sentences = sentences or SENTENCES
    rows = []
    for s_index, speaker in enumerate(speakers):
        # Speakers differ in how hard they are, so errors are not spread evenly.
        speaker_rate = rate * (0.4 + 1.2 * s_index / max(1, len(speakers) - 1))
        for i in range(clips_per_speaker):
            reference = sentences[(sentence_offset + s_index * 5 + i * 3) % len(sentences)]
            prediction = corrupt(reference, rng, speaker_rate)
            details = collect_data.error_details(reference, prediction, norm)
            logprob = round(-0.15 - 0.9 * details['wer'] - float(rng.random()) * 0.2, 4)
            n = len(rows)
            row = {'audio_id': f'{speaker}-{1000 + s_index}-{i:04d}', 'speaker_id': speaker,
                   'chapter_id': 1000 + s_index, 'reference_text': reference,
                   'predicted_text': prediction, 'wer': details['wer'],
                   'avg_logprob': '' if missing_logprob_every and n % missing_logprob_every == 0 else logprob,
                   'reference_words': details['reference_words'], 'word_errors': details['word_errors'],
                   'audio_seconds': round(2.0 + 0.4 * len(reference.split()), 3),
                   'processing_seconds': 0.5}
            if breakdown:
                for key in ('substitutions', 'deletions', 'insertions'):
                    row[key] = details[key]
            rows.append(row)
    return pd.DataFrame(rows, columns=RAW_TEST_COLUMNS if breakdown else RAW_TRAIN_COLUMNS)


def write_release(directory, speakers, clips_per_speaker, rates=(0.5, 0.3, 0.15), seed=7):
    """Three test-other CSVs (same clips, different error levels)."""
    base = make_raw(speakers, clips_per_speaker, seed)
    paths = {}
    for model, rate in zip(('tiny.en', 'base.en', 'small.en'), rates):
        frame = base.copy()
        rng = np.random.default_rng(seed + 100 * len(paths) + 1)
        norm = normalizer()
        for i, reference in enumerate(frame.reference_text):
            speaker_rate = rate * (0.4 + 1.2 * (i // clips_per_speaker) / max(1, len(speakers) - 1))
            prediction = corrupt(reference, rng, speaker_rate)
            details = collect_data.error_details(reference, prediction, norm)
            frame.loc[i, 'predicted_text'] = prediction
            for key, value in details.items():
                frame.loc[i, key] = value
            frame.loc[i, 'avg_logprob'] = round(-0.15 - 0.9 * details['wer'], 4)
        for key in ('reference_words', 'word_errors', 'substitutions', 'deletions', 'insertions'):
            frame[key] = frame[key].astype(int)
        path = Path(directory) / f'test-other_{model}_results.csv'
        frame.to_csv(path, index=False)
        paths[model] = path
    return paths


def write_processed(raw_path, processed_path):
    """Build the processed training file with the pipeline's own function."""
    with contextlib.redirect_stdout(io.StringIO()):
        preprocess_data.preprocess_data(raw_path, processed_path, preliminary=True)


class TestSyntheticData(unittest.TestCase):
    """The generator itself must produce what the real collector would."""

    def test_counts_match_text_and_layout(self):
        raw = make_raw([1, 2, 3], 3, seed=1)
        self.assertEqual(list(raw.columns), RAW_TEST_COLUMNS)
        preprocess_data.validate_raw(raw, require_breakdown=True, verify_transcripts=True)
        self.assertEqual(len(make_raw([1], 2, 1, breakdown=False).columns), 11)
        self.assertTrue(raw.audio_id.str.fullmatch(r'\d+-\d+-\d{4}').all())


# ======================================================================== word_errors.py

class TestWordErrorsSmoke(unittest.TestCase):
    def test_main_skip_models_writes_tables_and_figures_only_in_temp(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            raw = make_raw(list(range(101, 111)), 6, seed=3, breakdown=False)
            raw.to_csv(tmp / 'train.csv', index=False)
            before = set((ROOT / 'results').rglob('*')) if (ROOT / 'results').exists() else set()
            with skip_density_figure():
                quiet(we.main, ['--train', str(tmp / 'train.csv'), '--output-dir', str(tmp / 'study'),
                                '--derived-dir', str(tmp / 'derived'), '--max-speakers', '8',
                                '--n-jobs', '1', '--skip-models'])
            after = set((ROOT / 'results').rglob('*')) if (ROOT / 'results').exists() else set()
            self.assertEqual(before, after, 'word_errors wrote into the repo results folder')

            out = tmp / 'study'
            for name in ['error_by_frequency.csv', 'error_by_density_within_frequency.csv', 'error_by_category.csv',
                         'top30_error_words.csv', 'top30_substitution_pairs.csv', 'top20_deleted_words.csv',
                         'phone_confusion_counts.csv', 'consonant_confusion_matrix.csv',
                         'logit_odds_ratios.csv', 'logit_robust_odds_ratios.csv', 'run_info.json']:
                self.assertTrue((out / name).is_file(), name)
            # Output folder is not called "words", so figures go to <output>/figures.
            figures = list((out / 'figures').glob('*.png'))
            self.assertGreaterEqual(len(figures), 4)
            self.assertFalse((out / 'SUMMARY.md').exists())  # models skipped, no summary
            self.assertEqual(len(list((tmp / 'derived').glob('words_train_8spk.parquet'))), 1)

            run = json.loads((out / 'run_info.json').read_text())
            self.assertEqual(run['n_speakers'], 8)
            self.assertEqual(run['n_clips'], 48)
            self.assertEqual(run['mismatch_errors'], 0)
            self.assertEqual(run['mismatch_words'], 0)
            self.assertGreater(run['n_g2p_tokens'], 0)  # BLUNDERBUSS etc. exercise g2p

            odds = pd.read_csv(out / 'logit_odds_ratios.csv')
            self.assertEqual(list(odds.columns[:2]), ['term', 'label'])
            self.assertIn('const', set(odds.term))
            self.assertTrue(np.isfinite(odds.odds_ratio).all())
            self.assertTrue((odds.ci_low <= odds.odds_ratio).all() and (odds.odds_ratio <= odds.ci_high).all())
            freq = pd.read_csv(out / 'error_by_frequency.csv')
            self.assertEqual(list(freq.columns), ['band', 'label', 'lo', 'n', 'errors', 'rate', 'ci_low', 'ci_high'])
            self.assertEqual(int(freq.n.sum()), run['n_words'])
            self.assertFalse(freq[['n', 'errors', 'rate']].isna().any().any())
            cats = pd.read_csv(out / 'error_by_category.csv')
            self.assertEqual(set(cats.category), {'dictionary_source', 'word_class', 'homophone', 'letters'})

    def test_main_with_models_and_cv_speakers(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            make_raw(list(range(201, 209)), 6, seed=4, breakdown=False).to_csv(tmp / 'train.csv', index=False)
            with skip_density_figure():
                quiet(we.main, ['--train', str(tmp / 'train.csv'), '--output-dir', str(tmp / 'study'),
                                '--derived-dir', str(tmp / 'derived'), '--n-jobs', '1', '--cv-speakers', '6'])
            out = tmp / 'study'
            metrics = pd.read_csv(out / 'model_metrics.csv')
            deltas = pd.read_csv(out / 'model_deltas.csv')
            self.assertEqual(set(metrics.grouping), {'speaker', 'word_type'})
            self.assertEqual(set(metrics.model), {'logistic', 'boosting'})
            self.assertEqual(set(metrics.config), {'L', 'L+C', 'L+S', 'L+C+S', 'L+P'})
            self.assertFalse(metrics[['log_loss', 'auc', 'brier']].isna().any().any())
            self.assertTrue(metrics.auc.between(0, 1).all())
            self.assertFalse(deltas[['delta_log_loss', 'ci_low', 'ci_high']].isna().any().any())
            self.assertTrue((out / 'SUMMARY.md').is_file())
            run = json.loads((out / 'run_info.json').read_text())
            self.assertTrue(run['cv_subsampled'])
            self.assertEqual(run['cv_speakers'], 6)

    def test_parallel_table_matches_serial_table(self):
        raw = make_raw(list(range(301, 305)), 3, seed=5)
        serial, clips_serial = we.build_word_table(raw, n_jobs=1, chunk_size=4)
        parallel, clips_parallel = we.build_word_table(raw, n_jobs=2, chunk_size=4)
        pd.testing.assert_frame_equal(serial, parallel)
        pd.testing.assert_frame_equal(clips_serial, clips_parallel)
        self.assertTrue(clips_serial.errors_match.all() and clips_serial.words_match.all())


# ======================================================================== word types

class TestWordTypeFeatures(unittest.TestCase):
    """Neighbours, more-frequent neighbours, homophones and pronunciation variants on a toy lexicon.

    The toy words are real CMU dictionary words, because word_type_features takes the
    word's own pronunciation from the real dictionary through preprocess_data.pronounce_word
    and ignores its `cmu` argument for that (src/word_errors.py line 272). Only the neighbour
    index, the variant count and the frequencies come from the toy arguments.
    """
    PRONS = {'cat': ('K', 'AE', 'T'), 'bat': ('B', 'AE', 'T'), 'at': ('AE', 'T'), 'cast': ('K', 'AE', 'S', 'T'),
             'cut': ('K', 'AH', 'T'), 'dog': ('D', 'AO', 'G'), 'right': ('R', 'AY', 'T'),
             'write': ('R', 'AY', 'T'), 'rite': ('R', 'AY', 'T')}
    ZIPF = {'cat': 4.0, 'bat': 3.0, 'at': 7.0, 'cast': 3.5, 'cut': 5.0, 'dog': 5.0, 'right': 6.0,
            'write': 5.0, 'rite': 2.0, 'read': 5.5, 'the': 7.5}

    def features(self, vocab):
        toy_cmu = {w: [list(p)] for w, p in self.PRONS.items()}
        toy_cmu['read'] = [['R', 'IY1', 'D'], ['R', 'EH1', 'D']]
        toy_cmu['the'] = [['DH', 'AH0'], ['DH', 'AH1']]  # differ only in stress: one variant
        index = we.NeighbourIndex(self.PRONS)
        return we.word_type_features(vocab, index=index, cmu=toy_cmu, zipf_fn=lambda w: self.ZIPF.get(w, 4.5))

    def test_toy_pronunciations_match_the_real_dictionary(self):
        # Guards the premise of the tests below: the real dictionary gives the same sounds.
        for word, pron in self.PRONS.items():
            phones, source = preprocess_data.pronounce_word(word)
            self.assertEqual((tuple(phones), source), (pron, 'cmudict'), word)

    def test_neighbours_homophones_variants_and_frequency_comparison(self):
        f = self.features(['cat', 'dog', 'right', 'at', 'read', 'the'])
        # cat: substitutions bat, cut; deletion at; insertion cast. Of these, at (7) and cut (5)
        # are more frequent than cat (4); bat (3) and cast (3.5) are not.
        self.assertEqual(f.loc['cat', 'density'], 4)
        self.assertEqual(f.loc['cat', 'more_frequent_neighbours'], 2)
        self.assertEqual(f.loc['cat', 'homophones'], 0)
        self.assertEqual(f.loc['dog', 'density'], 0)
        self.assertEqual(f.loc['dog', 'more_frequent_neighbours'], 0)
        # right shares its sounds with write and rite, so it has two homophones and no neighbours.
        self.assertEqual(f.loc['right', 'homophones'], 2)
        self.assertEqual(f.loc['right', 'density'], 0)
        # at (AE T): insertion gives cat, bat, cast is two edits away; substitution none of length 2.
        self.assertEqual(f.loc['at', 'density'], 2)
        self.assertEqual(f.loc['at', 'more_frequent_neighbours'], 0)
        # Pronunciation variants count distinct stress-free pronunciations.
        self.assertEqual(f.loc['read', 'n_variants'], 2)
        self.assertEqual(f.loc['the', 'n_variants'], 1)
        self.assertEqual(f.loc['dog', 'n_variants'], 1)
        self.assertEqual(f.loc['cat', 'phones'], 'K AE T')
        self.assertEqual(f.loc['cat', 'n_syllables'], 1)
        self.assertEqual(f.loc['cat', 'in_cmudict'], 1)

    def test_features_attach_to_tokens_and_leave_non_words_empty(self):
        table = pd.DataFrame({
            'audio_id': pd.Categorical(['a', 'a', 'a']), 'position': np.array([0, 1, 2], dtype=np.int16),
            'n_words': np.array([3, 3, 3], dtype=np.int16), 'word': pd.Categorical(['cat', '25', 'dog'])})
        types = self.features(['cat', 'dog'])
        out, _ = we.attach_features(table, types=types)
        self.assertEqual(out.loc[0, 'density'], 4)
        self.assertTrue(np.isnan(out.loc[1, 'density']))
        self.assertEqual(list(out.rel_position), [0.0, 0.5, 1.0])
        self.assertEqual(list(out.is_last), [0, 0, 1])


# ======================================================================== banding

class TestFrequencyBanding(unittest.TestCase):
    def words_frame(self, zipfs):
        n = len(zipfs)
        return pd.DataFrame({
            'speaker_id': np.arange(n) % 4, 'error': np.array([1, 1, 0] * n)[:n].astype(np.int8),
            'zipf': np.array(zipfs, dtype=np.float32), 'n_phones': 3, 'density': 3, 'letters': 4,
            'in_cmudict': 1, 'is_function_word': 0, 'homophones': 0,
            'word': pd.Categorical([f'w{i}' for i in range(n)]),
            'status': pd.Categorical([['substitution', 'deletion', 'correct'][i % 3] for i in range(n)],
                                     categories=['correct', 'substitution', 'deletion']),
            'hyp_word': pd.Categorical(['x' if i % 3 == 0 else '' for i in range(n)])})

    def test_descriptives_half_unit_bands(self):
        # 2.9 belongs to the 2.5-3.0 band and 6.0 to 6.0-6.5; zipf 0 means not in the frequency list.
        zipfs = [2.9, 2.9, 6.0, 6.0, 6.0, 1.0, 0.0, 3.0, 7.99, 9.0]
        with TemporaryDirectory() as tmp:
            with skip_density_figure():
                res = we.descriptives(self.words_frame(zipfs), Path(tmp), Path(tmp) / 'fig')
            freq = res['freq'].set_index('label')
            self.assertEqual(freq.loc['2.5', 'n'], 2)
            self.assertEqual(freq.loc['2.5', 'band'], '2.5-3.0')
            self.assertEqual(freq.loc['6.0', 'n'], 3)
            self.assertEqual(freq.loc['6.0', 'band'], '6.0-6.5')
            self.assertEqual(freq.loc['3.0', 'n'], 1)
            self.assertEqual(freq.loc['1.0', 'n'], 1)
            self.assertEqual(freq.loc['OOV', 'n'], 1)
            # Anything at or above 7.9 is clipped into the top band.
            self.assertEqual(freq.loc['7.5', 'n'], 2)
            self.assertEqual(int(freq.n.sum()), len(zipfs))
            saved = pd.read_csv(Path(tmp) / 'error_by_frequency.csv', dtype={'label': str})
            self.assertEqual(list(saved.label), list(freq.index))
            # Density-within-frequency table uses the coarser edges: 2.9 is "<3", 6.0 is ">=6".
            dens = res['dens']
            self.assertEqual(int(dens[dens.freq_band == '<3'].n.sum()), 3)  # 2.9, 2.9, 1.0
            self.assertEqual(int(dens[dens.freq_band == '>=6'].n.sum()), 4)  # 6.0 x3 and 7.99 (9.0 is past the last edge)

    def test_cross_model_unit_bands_with_known_frequencies(self):
        # Pin word frequencies so a Zipf 2.9 word and a Zipf 6.0 word land in bands "2" and "6".
        def fake_zipf(word, lang='en'):
            return {'cat': 2.9, 'the': 6.0, 'sat': 0.0}.get(word, 4.5)
        sentences = ['THE CAT SAT ON THE MAT', 'THE CAT AND THE DOG', 'THE DOG SAT ON THE CAT'] + SENTENCES
        with TemporaryDirectory() as tmp:
            self._write_fixed_release(tmp, sentences)
            with mock.patch('wordfreq.zipf_frequency', fake_zipf):
                quiet(word_cross_model.main, ['--release-dir', tmp, '--output-dir', str(Path(tmp) / 'out'),
                                              '--figures-dir', str(Path(tmp) / 'fig'), '--n-jobs', '1'])
            freq = pd.read_csv(Path(tmp) / 'out' / 'error_by_frequency_by_model.csv', dtype={'label': str})
            raw_refs = pd.read_csv(Path(tmp) / 'test-other_base.en_results.csv').reference_text
            base = freq[freq.model == 'base.en'].set_index('label')
            # "sat" has Zipf 0 so it is out of vocabulary.
            self.assertEqual(set(base.index), {'2', '4', '6', 'OOV'})
            tokens = [w for s in raw_refs for w in normalizer()(s).split()]
            self.assertEqual(base.loc['2', 'n'], tokens.count('cat'))
            self.assertEqual(base.loc['6', 'n'], tokens.count('the'))
            self.assertEqual(base.loc['OOV', 'n'], tokens.count('sat'))
            self.assertEqual(base.loc['2', 'lo'], 2.0)
            self.assertEqual(base.loc['6', 'lo'], 6.0)

    @staticmethod
    def _write_fixed_release(directory, sentences):
        raw = make_raw(list(range(41, 49)), 4, seed=2, sentences=sentences, rate=0.0)
        norm = normalizer()
        for model, rate in (('tiny.en', 0.5), ('base.en', 0.35), ('small.en', 0.2)):
            rng = np.random.default_rng(len(model) + int(rate * 100))
            frame = raw.copy()
            for i, reference in enumerate(frame.reference_text):
                prediction = corrupt(reference, rng, rate)
                for key, value in collect_data.error_details(reference, prediction, norm).items():
                    frame.loc[i, key] = value
                frame.loc[i, 'predicted_text'] = prediction
            for key in ('reference_words', 'word_errors', 'substitutions', 'deletions', 'insertions'):
                frame[key] = frame[key].astype(int)
            frame.to_csv(Path(directory) / f'test-other_{model}_results.csv', index=False)


class TestDensityFigure(unittest.TestCase):
    def test_draws_when_a_cell_has_enough_words(self):
        dens = pd.DataFrame({'freq_band': ['<3', '<3', '3-4'], 'density_band': ['0', '1-2', '0'],
                             'n': [600, 700, 800], 'errors': [60, 140, 40], 'rate': [0.1, 0.2, 0.05],
                             'ci_low': [0.08, 0.15, 0.04], 'ci_high': [0.12, 0.25, 0.06]})
        with TemporaryDirectory() as tmp:
            we.fig_density(dens, Path(tmp))
            self.assertTrue((Path(tmp) / 'words_density_within_frequency.png').is_file())

    def test_crashes_when_no_cell_reaches_500_words(self):
        # Documents a fragility: a small run (for example --max-speakers) cannot draw this figure.
        dens = pd.DataFrame({'freq_band': ['<3'], 'density_band': ['0'], 'n': [20], 'errors': [2],
                             'rate': [0.1], 'ci_low': [0.05], 'ci_high': [0.2]})
        with TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                we.fig_density(dens, Path(tmp))


# ======================================================================== estimate_wer.py

def processed_fixture(tmp, speakers=range(11, 19), clips=6, missing_every=7):
    raw = make_raw(list(speakers), clips, seed=21, breakdown=False, missing_logprob_every=missing_every)
    raw_path, processed_path = Path(tmp) / 'train_raw.csv', Path(tmp) / 'train_processed.csv.gz'
    raw.to_csv(raw_path, index=False)
    write_processed(raw_path, processed_path)
    return raw, raw_path, processed_path


class TestEstimateSmoke(unittest.TestCase):
    def test_main_end_to_end(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            train, train_raw, train_processed = processed_fixture(tmp)
            release = tmp / 'release'
            release.mkdir()
            paths = write_release(release, list(range(901, 907)), 5)
            # A hypothesis with no avg_logprob must be handled (imputed from training rows).
            frame = pd.read_csv(paths['base.en'])
            frame.loc[0, 'avg_logprob'] = np.nan
            frame.to_csv(paths['base.en'], index=False)
            out, figures = tmp / 'estimation', tmp / 'figs'
            quiet(ew.main, ['--train-raw', str(train_raw), '--train-processed', str(train_processed),
                            '--test-raw', str(paths['tiny.en']), str(paths['base.en']), str(paths['small.en']),
                            str(tmp / 'missing_test_file.csv'),
                            '--output-dir', str(out), '--figure-dir', str(figures),
                            '--max-speakers', '6', '--threads', '1'])
            self.assertFalse((tmp / 'figures').exists())
            for name in ['cv_summary.csv', 'cv_comparisons.csv', 'test_predictions.csv.gz', 'test_metrics.csv',
                         'test_comparisons.csv', 'test_practical.csv', 'transfer.csv',
                         'permutation_importance.csv', 'SUMMARY.md']:
                self.assertTrue((out / name).is_file(), name)
            self.assertEqual(len(list(figures.glob('estimate_*.png'))), len(list(figures.glob('estimate_*.svg'))))
            self.assertGreaterEqual(len(list(figures.glob('estimate_*.png'))), 4)

            cv = pd.read_csv(out / 'cv_summary.csv')
            self.assertEqual(set(cv.n_speakers), {6})
            self.assertEqual(set(cv.n_clips), {36})
            self.assertEqual(set(cv.config), set(ew.CONFIG_ORDER))
            self.assertEqual(len(cv), 2 + 5 * 2)  # two constants plus five configs for each of two models
            self.assertFalse(cv[['mae', 'rmse', 'mae_ci_low', 'mae_ci_high']].isna().any().any())
            self.assertTrue((cv.mae_ci_low <= cv.mae).all() and (cv.mae <= cv.mae_ci_high).all())

            predictions = pd.read_csv(out / 'test_predictions.csv.gz', dtype={'audio_id': str})
            self.assertEqual(len(predictions), 30)
            self.assertEqual(list(predictions.columns), ['audio_id', 'speaker_id', 'actual_wer'] + ew.CONFIG_ORDER)
            self.assertFalse(predictions.isna().any().any())
            self.assertTrue((predictions[ew.CONFIG_ORDER] >= 0).all().all())
            test_actual = pd.read_csv(paths['base.en'], dtype={'audio_id': str}).set_index('audio_id').wer
            np.testing.assert_allclose(predictions.set_index('audio_id').actual_wer.sort_index(),
                                       test_actual.sort_index(), rtol=1e-5)

            transfer = pd.read_csv(out / 'transfer.csv')
            self.assertEqual(set(transfer.model_size), {'base.en', 'tiny.en', 'small.en'})
            # pearson is undefined when the tiny training set makes the model predict a constant
            self.assertFalse(transfer.drop(columns='pearson').isna().any().any())
            importance = pd.read_csv(out / 'permutation_importance.csv')
            self.assertEqual(set(importance.evaluated_on), {'test-other'})
            self.assertEqual(set(importance.feature), set(ew.config_columns([])['hypothesis_all']))
            self.assertIn('Independent test', (out / 'SUMMARY.md').read_text(encoding='utf-8'))

    def test_main_without_test_file_uses_cv_fold_for_importance(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            _, train_raw, train_processed = processed_fixture(tmp, speakers=range(11, 17), clips=5)
            out = tmp / 'estimation'
            quiet(ew.main, ['--train-raw', str(train_raw), '--train-processed', str(train_processed),
                            '--output-dir', str(out), '--threads', '1'])
            self.assertTrue((out / 'cv_summary.csv').is_file())
            self.assertFalse((out / 'test_predictions.csv.gz').exists())
            importance = pd.read_csv(out / 'permutation_importance.csv')
            self.assertTrue(importance.evaluated_on.str.contains('fold 0').all())
            # With no --figure-dir the figures go next to the output folder, still inside the temp dir.
            self.assertTrue(any((tmp / 'figures').glob('estimate_*.png')))

    def test_too_few_speakers_rejected(self):
        with TemporaryDirectory() as tmp:
            _, train_raw, train_processed = processed_fixture(tmp, speakers=range(11, 17), clips=2)
            with self.assertRaisesRegex(ValueError, 'at least 5'):
                quiet(ew.main, ['--train-raw', str(train_raw), '--train-processed', str(train_processed),
                                '--output-dir', str(Path(tmp) / 'o'), '--max-speakers', '3'])


class TestBuildMatricesFitsOnTrainingRowsOnly(unittest.TestCase):
    """Changing the evaluation rows must not move anything fitted on the training rows."""

    def setUp(self):
        raw = make_raw(list(range(11, 21)), 3, seed=31, breakdown=False, missing_logprob_every=6)
        self.raw = raw.sort_values('audio_id').reset_index(drop=True)
        speakers = sorted(self.raw.speaker_id.unique())
        self.val_speakers = speakers[-2:]
        self.val_mask = self.raw.speaker_id.isin(self.val_speakers).to_numpy()
        self.train_idx = np.flatnonzero(~self.val_mask)
        self.val_idx = np.flatnonzero(self.val_mask)

    def altered(self):
        """Same clips, but every validation row gets new text, new WER and new confidence."""
        frame = self.raw.copy()
        n = int(self.val_mask.sum())
        frame.loc[self.val_mask, 'reference_text'] = [SENTENCES[(i * 7 + 2) % len(SENTENCES)] for i in range(n)]
        frame.loc[self.val_mask, 'predicted_text'] = ['completely different words here 42'] * n
        frame.loc[self.val_mask, 'avg_logprob'] = -3.0
        frame.loc[self.val_mask, 'wer'] = 5.0
        return frame

    def matrices(self, frame):
        processed = preprocess_data.add_phonemes(frame)
        data = ft.prepare_dataset(processed)
        # prepare_dataset sorts by audio_id; frame is already sorted so row numbers agree.
        hyp = ew.hypothesis_features(processed)
        states = []
        real_fit = ft.fit_features

        def spy(*args, **kwargs):
            state = real_fit(*args, **kwargs)
            states.append(state)
            return state

        with mock.patch.object(ft, 'fit_features', spy):
            xtr, xo, ref_cols, median = ew.build_matrices(data, hyp, self.train_idx, data, hyp, self.val_idx)
        self.assertEqual(len(states), 1)
        return xtr, xo, ref_cols, median, states[0]

    def test_training_matrix_median_and_reference_state_ignore_evaluation_rows(self):
        a = self.matrices(self.raw)
        b = self.matrices(self.altered())
        train_logprob = pd.to_numeric(self.raw.loc[self.train_idx, 'avg_logprob'], errors='coerce')
        self.assertTrue(train_logprob.isna().any(), 'fixture needs a missing confidence among training rows')
        pd.testing.assert_frame_equal(a[0], b[0])
        self.assertEqual(a[2], b[2])
        self.assertEqual(a[3], b[3])
        self.assertEqual(a[4], b[4])
        # Control: the evaluation matrix does see the change, so the comparison above has teeth.
        self.assertFalse(a[1].equals(b[1]))
        self.assertFalse(np.allclose(a[1]['avg_logprob'], b[1]['avg_logprob']))

    def test_median_comes_from_training_rows_and_fills_both_sides(self):
        xtr, xo, _, median, _ = self.matrices(self.raw)
        known = self.raw.loc[self.train_idx, 'avg_logprob']
        known = pd.to_numeric(known, errors='coerce').dropna()
        self.assertAlmostEqual(median, float(known.median()))
        self.assertTrue(np.isfinite(xtr.to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(xo.to_numpy(dtype=float)).all())
        filled = xo.loc[xo.logprob_missing == 1, 'avg_logprob']
        self.assertTrue((filled == median).all())

    def test_changing_training_rows_does_change_the_fit(self):
        frame = self.raw.copy()
        frame.loc[self.train_idx, 'avg_logprob'] = -2.0
        a, b = self.matrices(self.raw), self.matrices(frame)
        self.assertNotEqual(a[3], b[3])

    def test_without_reference_features_only_hypothesis_columns(self):
        processed = preprocess_data.add_phonemes(self.raw)
        data = ft.prepare_dataset(processed)
        hyp = ew.hypothesis_features(processed)
        xtr, xo, ref_cols, _ = ew.build_matrices(data, hyp, self.train_idx, None, hyp, self.val_idx)
        self.assertEqual(ref_cols, [])
        self.assertEqual(list(xtr.columns), list(hyp.columns))
        self.assertEqual(len(xo), len(self.val_idx))


# ======================================================================== word_cross_model.py

class TestWordCrossModelSmoke(unittest.TestCase):
    def test_main_end_to_end(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_release(tmp, list(range(51, 59)), 5, rates=(0.5, 0.35, 0.2))
            out, figures = tmp / 'cross', tmp / 'figs'
            quiet(word_cross_model.main, ['--release-dir', str(tmp), '--output-dir', str(out),
                                          '--figures-dir', str(figures), '--n-jobs', '1'])
            for name in ['sanity_check.csv', 'word_error_rates.csv', 'error_by_frequency_by_model.csv',
                         'logit_odds_ratios_by_model.csv', 'error_overlap.csv',
                         'top20_wrong_for_all_three.csv', 'WORDS_SUMMARY.md']:
                self.assertTrue((out / name).is_file(), name)
            self.assertEqual(sorted(p.name for p in figures.glob('*.png')),
                             ['words_cross_model_frequency.png', 'words_cross_model_odds.png'])

            sanity = pd.read_csv(out / 'sanity_check.csv')
            self.assertEqual(list(sanity.model), ['tiny.en', 'base.en', 'small.en'])
            self.assertEqual(set(sanity.clips), {40})
            self.assertEqual(set(sanity.speakers), {8})
            self.assertEqual(set(sanity.error_count_mismatches), {0})
            self.assertEqual(set(sanity.word_count_mismatches), {0})
            self.assertEqual(sanity.tokens.nunique(), 1)

            rates = pd.read_csv(out / 'word_error_rates.csv')
            self.assertEqual(len(rates), 3)
            self.assertEqual(rates.n_words.nunique(), 1)
            self.assertFalse(rates.isna().any().any())
            self.assertTrue((rates.ci_low <= rates.error_rate).all() and (rates.error_rate <= rates.ci_high).all())
            # Bigger models should not make more word errors on this synthetic ordering.
            self.assertGreater(rates.error_rate.iloc[0], rates.error_rate.iloc[2])

            overlap = pd.read_csv(out / 'error_overlap.csv')
            self.assertEqual(len(overlap), 6)
            self.assertTrue(overlap.p_b_wrong_given_a_wrong.between(0, 1).all())
            odds = pd.read_csv(out / 'logit_odds_ratios_by_model.csv')
            self.assertEqual(set(odds.model), {'tiny.en', 'base.en', 'small.en'})
            self.assertTrue(np.isfinite(odds.odds_ratio).all())
            top = pd.read_csv(out / 'top20_wrong_for_all_three.csv')
            self.assertLessEqual(len(top), 20)
            self.assertTrue((top.wrong_for_all_three <= top.occurrences).all())
            self.assertIn('Word-level errors across', (out / 'WORDS_SUMMARY.md').read_text(encoding='utf-8'))


def aligned_words():
    base = pd.DataFrame({'audio_id': pd.Categorical(['a', 'a', 'b']),
                         'position': np.array([0, 1, 0], dtype=np.int16),
                         'word': pd.Categorical(['one', 'two', 'three'])})
    return {m: base.copy() for m in word_cross_model.MODELS}


class TestCheckAligned(unittest.TestCase):
    def test_identical_tokens_pass(self):
        word_cross_model.check_aligned(aligned_words())

    def test_misaligned_input_exits(self):
        # check_aligned raises SystemExit (not ValueError), so a caller catching Exception misses it.
        cases = {
            'different word': lambda w: w.update({'small.en': w['small.en'].assign(word=pd.Categorical(['one', 'two', 'four']))}),
            'different clip': lambda w: w.update({'base.en': w['base.en'].assign(audio_id=pd.Categorical(['a', 'b', 'b']))}),
            'different position': lambda w: w.update({'base.en': w['base.en'].assign(position=np.array([0, 2, 0], dtype=np.int16))}),
        }
        for name, change in cases.items():
            words = aligned_words()
            change(words)
            with self.assertRaises(SystemExit, msg=name) as caught:
                word_cross_model.check_aligned(words)
            self.assertIn('do not line up', str(caught.exception.code))

    def test_missing_tokens_exit(self):
        words = aligned_words()
        words['small.en'] = words['small.en'].iloc[:2]
        with self.assertRaises(SystemExit):
            word_cross_model.check_aligned(words)


# ======================================================================== cross_model.py

class TestCrossModelSmoke(unittest.TestCase):
    def test_main_skip_transfer(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            write_release(tmp, list(range(61, 67)), 4)
            out, figures = tmp / 'cross', tmp / 'figs'
            code = quiet(cross_model.main, ['--release-dir', str(tmp), '--output-dir', str(out),
                                            '--figures-dir', str(figures), '--skip-transfer'])
            self.assertEqual(code, 0)
            for name in ['error_summary.csv', 'agreement.csv', 'paired_reduction.csv', 'run.json']:
                self.assertTrue((out / name).is_file(), name)
            self.assertFalse((out / 'difficulty_transfer.csv').exists())
            for name in ['cross_model_wer', 'cross_model_agreement']:
                for ext in ('png', 'svg'):
                    self.assertTrue((figures / f'{name}.{ext}').is_file(), f'{name}.{ext}')
            summary = pd.read_csv(out / 'error_summary.csv')
            self.assertEqual(list(summary.model), ['tiny.en', 'base.en', 'small.en'])
            self.assertEqual(set(summary.clips), {24})
            self.assertEqual(set(summary.speakers), {6})
            self.assertFalse(summary.isna().any().any())
            self.assertTrue((summary.corpus_wer_ci_low <= summary.corpus_wer).all())
            self.assertTrue((summary.corpus_wer <= summary.corpus_wer_ci_high).all())
            agree = pd.read_csv(out / 'agreement.csv')
            self.assertEqual(len(agree), 3)
            self.assertTrue(np.isfinite(agree.clip_spearman).all())
            reduction = pd.read_csv(out / 'paired_reduction.csv')
            self.assertEqual(len(reduction), 3)
            self.assertEqual(set(reduction.speakers), {6})
            run = json.loads((out / 'run.json').read_text())
            self.assertEqual((run['clips'], run['speakers']), (24, 6))

    def test_main_with_transfer_fits_on_training_file(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            release = tmp / 'release'
            release.mkdir()
            write_release(release, list(range(71, 77)), 4)
            _, _, train_processed = processed_fixture(tmp, speakers=range(11, 19), clips=4)
            out = tmp / 'cross'
            quiet(cross_model.main, ['--release-dir', str(release), '--train-processed', str(train_processed),
                                     '--output-dir', str(out), '--figures-dir', str(tmp / 'figs')])
            moved = pd.read_csv(out / 'difficulty_transfer.csv')
            self.assertEqual(list(moved.target_model), ['tiny.en', 'base.en', 'small.en'])
            for column in ['mae', 'rmse', 'median_baseline_mae', 'spearman']:
                self.assertIn(column, moved.columns)
            self.assertFalse(moved[['mae', 'median_baseline_mae']].isna().any().any())
            self.assertTrue((moved.mae >= 0).all())


# ======================================================================== report_figures.py

def q1_q3_frames(n_clips=24, n_speakers=6, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f'{900 + i % n_speakers}-1-{i:04d}' for i in range(n_clips)]
    speakers = [str(900 + i % n_speakers) for i in range(n_clips)]
    actual = np.round(rng.random(n_clips) * 0.6, 4)
    q3 = pd.DataFrame({'audio_id': ids, 'speaker_id': speakers, 'actual_wer': actual})
    for config in ew.CONFIG_ORDER:
        q3[config] = np.round(np.abs(actual + rng.normal(0, 0.1, n_clips)), 4)
    rows = []
    for model, config in [('median', 'constant'), ('hist_gradient_boosting', 'text'),
                          ('hist_gradient_boosting', 'text_coverage'), ('hist_gradient_boosting', 'all'),
                          ('ridge', 'all')]:
        frame = pd.DataFrame({'audio_id': ids, 'speaker_id': speakers, 'model': model, 'feature_config': config,
                              'actual_wer': actual,
                              'predicted_wer': np.round(np.abs(actual + rng.normal(0, 0.12, n_clips)), 4)})
        rows.append(frame)
    return pd.concat(rows, ignore_index=True), q3


class TestReportFigures(unittest.TestCase):
    def write(self, tmp, q1, q3):
        q1_path, q3_path = Path(tmp) / 'q1.csv.gz', Path(tmp) / 'q3.csv.gz'
        q1.to_csv(q1_path, index=False)
        q3.to_csv(q3_path, index=False)
        return q1_path, q3_path

    def test_main_writes_table_and_figure_to_given_paths(self):
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            q1_path, q3_path = self.write(tmp, *q1_q3_frames())
            quiet(report_figures.main, ['--q1-predictions', str(q1_path), '--q3-predictions', str(q3_path),
                                        '--output', str(tmp / 'fig' / 'summary'), '--table', str(tmp / 'table.csv')])
            table = pd.read_csv(tmp / 'table.csv')
            self.assertEqual(list(table.columns), ['predictor', 'mae', 'ci_low', 'ci_high', 'better_than_median'])
            self.assertEqual(list(table.predictor), [bar[0] for bar in report_figures.BARS])
            self.assertFalse(table.isna().any().any())
            self.assertTrue((table.ci_low <= table.mae).all() and (table.mae <= table.ci_high).all())
            self.assertEqual(table.better_than_median.iloc[0], 0.0)
            for ext in ('png', 'svg'):
                self.assertTrue((tmp / 'fig' / f'summary.{ext}').is_file())

    def test_load_returns_aligned_columns(self):
        with TemporaryDirectory() as tmp:
            q1_path, q3_path = self.write(tmp, *q1_q3_frames())
            predictions, actual, speakers = report_figures.load(q1_path, q3_path)
            self.assertEqual(predictions.shape, (24, len(report_figures.BARS)))
            self.assertTrue(predictions.index.equals(actual.index))
            self.assertTrue(speakers.index.equals(actual.index))
            self.assertFalse(predictions.isna().any().any())

    def test_load_rejects_different_clips(self):
        q1, q3 = q1_q3_frames()
        for name, change in {
            'clip missing from one Q1 model': lambda a, b: (a.drop(a[(a.feature_config == 'text') &
                                                                    (a.audio_id == a.audio_id.iloc[3])].index), b),
            'clip missing from Q3': lambda a, b: (a, b.iloc[1:]),
            'different clip id': lambda a, b: (a.assign(audio_id=a.audio_id.str.replace('-0005', '-9005')), b),
        }.items():
            with TemporaryDirectory() as tmp:
                a, b = change(q1.copy(), q3.copy())
                q1_path, q3_path = self.write(tmp, a, b)
                with self.assertRaisesRegex(ValueError, 'test sets differ', msg=name):
                    report_figures.load(q1_path, q3_path)

    def test_load_rejects_different_actual_wer(self):
        q1, q3 = q1_q3_frames()
        q1.loc[(q1.feature_config == 'all') & (q1.model == 'hist_gradient_boosting') &
               (q1.audio_id == q1.audio_id.iloc[2]), 'actual_wer'] += 0.05
        with TemporaryDirectory() as tmp:
            q1_path, q3_path = self.write(tmp, q1, q3)
            with self.assertRaisesRegex(ValueError, 'test sets differ'):
                report_figures.load(q1_path, q3_path)

    def test_tiny_actual_wer_differences_are_tolerated(self):
        q1, q3 = q1_q3_frames()
        q1['actual_wer'] = q1.actual_wer + 1e-9
        with TemporaryDirectory() as tmp:
            q1_path, q3_path = self.write(tmp, q1, q3)
            report_figures.load(q1_path, q3_path)


if __name__ == '__main__':
    unittest.main()
