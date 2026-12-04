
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


# ========== EXPERIMENTS ==========

from experiments import (BASELINE_NAMES, MODEL_NAMES, FEATURE_CONFIGS,
                         make_model, select_features, predict_wer,
                         regression_metrics, speaker_macro_mae)
from sklearn.exceptions import ConvergenceWarning
import warnings


class TestExperiments(unittest.TestCase):
    def test_nine_feature_configurations(self):
        # A full 20-bigram vocabulary gives the expected production dimensions.
        state = {'top_bigrams': [f'AA_{p}' for p in
                                 'AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH K'.split()]}
        configs = feature_columns(state)
        expected = {'text': 7, 'text_coverage': 8, 'phonetic': 68,
                    'text_structure': 14, 'text_unigrams': 47,
                    'text_bigrams': 28, 'text_diversity_rarity': 11,
                    'text_phonetic': 75, 'all': 76}
        self.assertEqual(tuple(configs), FEATURE_CONFIGS)
        self.assertEqual({k: len(v) for k, v in configs.items()}, expected)
        for columns in configs.values():
            self.assertEqual(len(columns), len(set(columns)))
            self.assertTrue(set(columns) <= set(configs['all']))
        self.assertEqual(set(configs['text_phonetic']),
                         set(configs['text']) | set(configs['phonetic']))
        self.assertEqual(set(configs['all']) - set(configs['text_phonetic']),
                         {'g2p_word_ratio'})
        self.assertFalse(set(configs['all']) & {'audio_id', 'speaker_id', 'wer', 'predicted_text'})

    def test_feature_selection_uses_fold_allowlist(self):
        data = prepare_dataset(TestFeatureEngineering().fixture())
        state = fit_features(data, [0, 1, 2, 3, 4, 5])
        X = transform_features(data, [6], state)
        X['wer'] = 99
        for name in FEATURE_CONFIGS:
            selected = select_features(X, state, name)
            self.assertEqual(selected.columns.tolist(), feature_columns(state)[name])
            self.assertNotIn('wer', selected.columns)
        with self.assertRaises(ValueError):
            select_features(X, state, 'unknown')
        with self.assertRaises(ValueError):
            select_features(X.drop(columns=['num_words']), state, 'text')
        X.loc[0, 'num_words'] = np.nan
        with self.assertRaises(ValueError):
            select_features(X, state, 'text')

    def test_constant_baselines(self):
        X = np.zeros((3, 1))
        y = [0., 0., 3.]
        for name, expected in [('mean', 1.), ('median', 0.)]:
            model = make_model(name).fit(X, y)
            np.testing.assert_allclose(predict_wer(model, [[100.], [-100.]]), expected)

    def test_nonnegative_predictions(self):
        class FixedModel:
            def predict(self, X):
                return [-0.5, 0., 0.4, 2.5]
        np.testing.assert_allclose(predict_wer(FixedModel(), np.zeros((4, 1))),
                                   [0., 0., 0.4, 2.5])

    def test_invalid_predictions(self):
        class BadModel:
            def predict(self, X):
                return [np.nan]
        with self.assertRaises(ValueError):
            predict_wer(BadModel(), [[0.]])
        class WrongLength:
            def predict(self, X):
                return [0., 1.]
        with self.assertRaises(ValueError):
            predict_wer(WrongLength(), [[0.]])

    def test_regression_metrics(self):
        metrics = regression_metrics([0., 1., 2.], [0., 0., 2.])
        self.assertAlmostEqual(metrics['mae'], 1/3)
        self.assertAlmostEqual(metrics['rmse'], np.sqrt(1/3))
        self.assertAlmostEqual(metrics['r2'], 0.5)
        self.assertLess(regression_metrics([0., 1.], [3., 3.])['r2'], 0)

    def test_undefined_r2(self):
        self.assertIsNone(regression_metrics([0.], [0.])['r2'])
        self.assertIsNone(regression_metrics([1., 1.], [1., 2.])['r2'])

    def test_invalid_metric_inputs(self):
        for actual, predicted in [([], []), ([0.], [0., 1.]),
                                  ([np.inf], [0.]), ([0.], [np.nan]),
                                  ([-1.], [0.]), ([0.], [-1.]),
                                  ([[0.]], [[0.]])]:
            with self.subTest(actual=actual, predicted=predicted):
                with self.assertRaises(ValueError):
                    regression_metrics(actual, predicted)

    def test_speaker_macro_mae(self):
        actual = [0., 0., 0., 0.]
        predicted = [0., 0., 0., 2.]
        self.assertAlmostEqual(regression_metrics(actual, predicted)['mae'], 0.5)
        self.assertAlmostEqual(speaker_macro_mae(actual, predicted, ['a','a','a','b']), 1.)
        for groups in [['a'], ['a','a','a',None], ['a','a','a','']]:
            with self.assertRaises(ValueError):
                speaker_macro_mae(actual, predicted, groups)

    def test_scaling_uses_training_rows_only(self):
        X_train = np.array([[0., 2.], [2., 4.], [4., 6.]])
        X_val = np.array([[1000., 2000.]])
        for name in ('ridge', 'mlp'):
            model = make_model(name, smoke=True)
            # Three-row fixture is smaller than the smoke mini-batch.
            if name == 'mlp':
                model.set_params(mlpregressor__batch_size=3)
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', ConvergenceWarning)
                model.fit(X_train, [0., 0.5, 1.])
            scaler = model.named_steps['standardscaler']
            np.testing.assert_allclose(scaler.mean_, [2., 4.])
            predict_wer(model, X_val)
            np.testing.assert_allclose(scaler.mean_, [2., 4.])

    def test_model_configuration(self):
        for smoke in (False, True):
            hgb = make_model('hist_gradient_boosting', smoke=smoke)
            mlp = make_model('mlp', smoke=smoke).named_steps['mlpregressor']
            self.assertFalse(hgb.early_stopping)
            self.assertFalse(mlp.early_stopping)
            self.assertGreater(mlp.n_iter_no_change, mlp.max_iter)
            self.assertEqual(hgb.max_iter, 5 if smoke else 200)
            self.assertEqual(mlp.max_iter, 3 if smoke else 150)
            self.assertEqual(make_model('random_forest', smoke=smoke).n_estimators,
                             5 if smoke else 100)
        self.assertIsNot(make_model('ridge'), make_model('ridge'))
        with self.assertRaises(ValueError):
            make_model('unknown')

    def test_all_models_fit_and_predict(self):
        rng = np.random.default_rng(42)
        X = rng.normal(size=(80, 4))
        y = np.maximum(0, 0.2 + 0.1 * X[:, 0])
        for name in BASELINE_NAMES + MODEL_NAMES:
            with self.subTest(model=name):
                model = make_model(name, smoke=True, n_jobs=1)
                with warnings.catch_warnings():
                    # A three-epoch MLP is deliberately not converged.
                    warnings.simplefilter('ignore', ConvergenceWarning)
                    model.fit(X[:64], y[:64])
                predictions = predict_wer(model, X[64:])
                self.assertEqual(predictions.shape, (16,))
                self.assertTrue(np.isfinite(predictions).all())
                self.assertTrue((predictions >= 0).all())
                self.assertTrue(np.isfinite(regression_metrics(y[64:], predictions)['mae']))


# ========== GROUPED EXPERIMENT INTEGRATION ==========

from tempfile import TemporaryDirectory
from unittest.mock import patch
from threadpoolctl import threadpool_limits
import joblib
import experiments as exp


class TestUnifiedExperiments(unittest.TestCase):
    def fixture(self):
        # Eight distinct speakers with two clips each; unique audio identifiers.
        rows = []
        source = TestFeatureEngineering().fixture()
        for i in range(8):
            for j in range(2):
                row = source.iloc[(i+j) % len(source)].to_dict()
                row.update(audio_id=f'{i}-{j}', speaker_id=f's{i}', wer=(i+j)/10)
                rows.append(row)
        return pd.DataFrame(rows)

    def test_ablation_columns(self):
        state = {'top_bigrams': ['K_AE', 'AE_T']}
        configs = exp.experiment_columns(state)
        for name, removed in zip(exp.ABLATIONS, [exp.STRUCTURE, exp.UNIGRAMS,
                                                ['bi_K_AE', 'bi_AE_T'], exp.DIVERSITY]):
            self.assertEqual(configs[name], [c for c in configs['all'] if c not in removed])
            self.assertTrue(set(configs[exp.CONTROL]) <= set(configs[name]))

    def test_smoke_split_reproducible_and_disjoint(self):
        frame = self.fixture()
        train, test = exp.smoke_split(frame, 6, 2)
        a, b = exp.smoke_split(frame.sample(frac=1, random_state=3), 6, 2)
        self.assertEqual(set(train.audio_id), set(a.audio_id))
        self.assertEqual(set(test.audio_id), set(b.audio_id))
        self.assertEqual(train.speaker_id.nunique(), 6)
        self.assertEqual(test.speaker_id.nunique(), 2)
        self.assertEqual(len(train), 12)
        exp.require_disjoint(train, test)
        with self.assertRaises(ValueError):
            exp.smoke_split(frame, 7, 2)

    def test_overlap_rejection(self):
        train = pd.DataFrame({'speaker_id':['a'], 'audio_id':['clip1']})
        for test in [pd.DataFrame({'speaker_id':['a'], 'audio_id':['clip2']}),
                     pd.DataFrame({'speaker_id':['b'], 'audio_id':['clip1']})]:
            with self.assertRaises(ValueError):
                exp.require_disjoint(train, test)

    def test_model_selection_core_only_and_ties(self):
        rows = [{'model':m, 'feature_config':c, 'mae':1.0} for m,c in exp.core_pairs()]
        frame = pd.DataFrame(rows)
        frame.loc[(frame.model == 'ridge') & (frame.feature_config == 'all'), 'mae'] = .3
        frame.loc[(frame.model == 'ridge') & (frame.feature_config == 'text_coverage'), 'mae'] = .2
        frame.loc[(frame.model == 'mlp') & (frame.feature_config == 'text'), 'mae'] = .1
        frame.loc[frame.model == 'median', 'mae'] = .01
        frame = pd.concat([frame, pd.DataFrame([{'model':'ridge', 'feature_config':exp.ABLATIONS[0], 'mae':0.0}])], ignore_index=True)
        selection = exp.select_models(frame)
        self.assertEqual(selection['primary_family'], 'ridge')
        self.assertEqual(selection['best_predictive_model'], ['mlp','text'])
        self.assertEqual(len(selection['final_pairs']), 6)
        self.assertEqual(selection, exp.select_models(frame.sample(frac=1, random_state=2)))
        frame.loc[frame.feature_config != exp.ABLATIONS[0], 'mae'] = 1.
        self.assertEqual(exp.select_models(frame)['primary_family'], sorted(exp.MODEL_NAMES)[0])

    def pair_fixture(self):
        metadata = pd.DataFrame({'audio_id':['a','b','c'], 'speaker_id':['s1','s1','s2'], 'wer':[0.,0.,0.]})
        c = exp.prediction_frame(metadata, ('ridge','text_coverage'), [2.,2.,1.], [0,0,1])
        e = exp.prediction_frame(metadata, ('ridge','all'), [1.,1.,2.], [0,0,1])
        return c,e

    def test_paired_statistics_weighting_and_reproducibility(self):
        c,e = self.pair_fixture()
        stats = exp.paired_statistics(c, e, n_boot=200, n_perm=300)
        self.assertAlmostEqual(stats['delta_mae'], 1/3)
        self.assertAlmostEqual(stats['delta_speaker_macro_mae'], 0.)
        self.assertAlmostEqual(stats['relative_mae_improvement'], 1/5)
        self.assertEqual(stats['n_speakers'], 2)
        self.assertEqual(stats, exp.paired_statistics(c, e.iloc[::-1], n_boot=200, n_perm=300))
        self.assertTrue(0 < stats['p_value'] <= 1)
        equal = exp.paired_statistics(c,c,n_boot=20,n_perm=20)
        self.assertEqual(equal['delta_ci_low'], 0.)
        self.assertEqual(equal['delta_ci_high'], 0.)
        self.assertEqual(equal['p_value'], 1.)

    def test_paired_statistics_rejects_misalignment(self):
        c,e = self.pair_fixture()
        for bad in [e.iloc[:2], pd.concat([e,e.iloc[:1]], ignore_index=True),
                    e.assign(speaker_id='other'), e.assign(actual_wer=1.), e.assign(fold=9)]:
            with self.assertRaises(ValueError):
                exp.paired_statistics(c,bad,n_boot=10)

    def test_production_split_names(self):
        exp.validate_declared_path('train-other-500_base.en_processed.csv.gz', 'train-other-500')
        exp.validate_declared_path('test-other_base.en_processed.csv', 'test-other')
        for path in ('dev-other_base.en_processed.csv','test-other_base.en_processed.csv','train-other-500_tiny_processed.csv'):
            with self.assertRaises(ValueError):
                exp.validate_declared_path(path,'train-other-500')

    def test_end_to_end_smoke_and_artifacts(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, run = root/'preliminary.csv', root/'smoke'
            self.fixture().to_csv(source, index=False)
            with threadpool_limits(limits=1):
                self.assertEqual(exp.main(['smoke','--train',str(source),'--output-dir',str(run),
                                           '--max-speakers','6','--test-speakers','2']), 0)
            config = exp.read_json(run/'run_config.json')
            self.assertTrue(config['smoke'])
            self.assertEqual(config['training_data']['speakers'],6)
            self.assertEqual(config['smoke_holdout']['speakers'],2)
            self.assertTrue(exp.read_json(run/'evaluation_complete.json')['smoke'])
            summary = pd.read_csv(run/'cv_summary.csv')
            self.assertEqual(len(summary),42)
            metrics = pd.read_csv(run/'cv_fold_metrics.csv')
            self.assertEqual(len(metrics),210)
            self.assertEqual(metrics.groupby(exp.KEY).fold.nunique().min(),5)
            oof = pd.read_csv(run/'cv_predictions.csv.gz', dtype={'audio_id':str,'speaker_id':str})
            self.assertEqual(len(oof),42*12)
            self.assertFalse(oof.duplicated(exp.KEY+['audio_id']).any())
            self.assertEqual(oof.groupby('speaker_id').fold.nunique().max(),1)
            self.assertTrue((oof.predicted_wer >= 0).all())
            self.assertEqual(len(pd.read_csv(run/'ablation_summary.csv')),20)
            comparisons = pd.read_csv(run/'cv_comparisons.csv')
            self.assertTrue(comparisons.p_value.isna().all())
            test_comparisons = pd.read_csv(run/'test_comparisons.csv')
            self.assertEqual(test_comparisons.p_value.notna().sum(),1)
            frame = exp.read_frame(source)
            dev_frame,test_frame = exp.smoke_split(frame,6,2)
            dev,test = prepare_dataset(dev_frame),prepare_dataset(test_frame)
            assignments = make_folds(dev)
            for fold in range(5):
                state = exp.read_json(run/'feature_states'/f'fold_{fold}_state.json')
                expected = fit_features(dev,np.flatnonzero(assignments.fold.to_numpy()!=fold))
                self.assertEqual(state,expected)
            state = exp.read_json(run/'final_train_state.json')
            self.assertEqual(state,fit_features(dev,np.arange(len(dev.metadata))))
            final = exp.read_json(run/'fitted_models.json')
            X = transform_features(test,np.arange(len(test.metadata)),state)
            saved = pd.read_csv(run/'test_predictions.csv.gz', dtype={'audio_id':str,'speaker_id':str})
            self.assertEqual(len(saved),len(final['models'])*len(test.metadata))
            self.assertFalse(set(oof.speaker_id) & set(saved.speaker_id))
            for entry in final['models']:
                model, feature_config = entry['model'],entry['feature_config']
                estimator = joblib.load(run/'models'/entry['filename'])
                predictions = predict_wer(estimator,exp.model_inputs(X,state,model,feature_config))
                actual = saved[(saved.model==model)&(saved.feature_config==feature_config)]
                self.assertEqual(actual.audio_id.tolist(),test.metadata.audio_id.tolist())
                np.testing.assert_allclose(predictions,actual.predicted_wer,atol=1e-12)
            # Re-running must not overwrite completed results.
            with self.assertRaises(FileExistsError):
                exp.main(['smoke','--train',str(source),'--output-dir',str(run)])
            # Reject a smoke run before opening a final test or training source.
            for mode, flag in [('fit','--train'),('evaluate','--test')]:
                with self.assertRaisesRegex(ValueError,'Smoke runs'):
                    exp.main([mode,flag,str(root/'missing.csv'),'--run-dir',str(run)])
            # Reject overlap before producing new evaluation outputs.
            with self.assertRaisesRegex(ValueError,'overlap'):
                exp.evaluate_final(dev,source,run,smoke=True)
            # Reject modified frozen state before loading models or fitting anything.
            state_path = run/'final_train_state.json'
            state_path.write_text(state_path.read_text()+' ')
            with patch.object(joblib,'load',side_effect=AssertionError('must not load')):
                with self.assertRaisesRegex(ValueError,'hash mismatch'):
                    exp.evaluate_final(test,source,run,smoke=True)


# ========== VISUALIZATION ==========

import visualize as viz


class TestVisualization(unittest.TestCase):
    def fixture(self):
        frame = pd.DataFrame({'audio_id':['a','b','c','d','e','f'],
            'speaker_id':['1','1','2','2','3','3'],
            'actual_wer':[0,.1,.25,.5,1,3], 'predicted_wer':[.1,.1,.2,.7,1.5,2.5],
            'num_words':[1,5,10,20,40,41], 'fold':[0,0,1,1,2,2],
            'model':'ridge', 'feature_config':'all', 'reference_text':'CAT',
            'predicted_text':'DOG'})
        frame['absolute_error'] = abs(frame.actual_wer-frame.predicted_wer)
        return frame

    def test_wer_summary_retains_extremes(self):
        stats = viz.wer_summary([0,.1,1,3,100])
        self.assertEqual(stats['max_wer'],100)
        self.assertEqual(stats['above_one_clips'],2)
        self.assertEqual(stats['zero_wer_clips'],1)
        for bad in [[],[-1],[np.inf],[np.nan]]:
            with self.assertRaises(ValueError):
                viz.wer_summary(bad)

    def test_strata_include_boundaries_and_extreme_values(self):
        df = self.fixture()
        wer = viz.bin_summary(df,'actual_wer',viz.WER_EDGES,viz.WER_LABELS)
        length = viz.bin_summary(df,'num_words',viz.LENGTH_EDGES,viz.LENGTH_LABELS)
        self.assertEqual(wer.n_clips.tolist(),[1,1,1,1,1,1])
        self.assertEqual(length.n_clips.tolist(),[2,1,1,1,1])
        self.assertAlmostEqual(wer.iloc[-1].mae,.5)
        self.assertAlmostEqual(np.average(wer.mae,weights=wer.n_clips),df.absolute_error.mean())
        empty = viz.bin_summary(df.iloc[:1],'actual_wer',viz.WER_EDGES,viz.WER_LABELS)
        self.assertTrue(empty.mae.iloc[1:].isna().all())

    def test_prediction_alignment_rejects_wrong_ids_values_or_folds(self):
        df = self.fixture()
        source = df[viz.IDS+['num_words','reference_text','predicted_text']].assign(wer=df.actual_wer)
        assignments = df[viz.IDS+['fold']]
        pred = df.drop(columns=['num_words','reference_text','predicted_text'])
        result = viz.align_predictions(pred.iloc[::-1],source,assignments)
        self.assertEqual(result.audio_id.tolist(),df.audio_id.tolist())
        for bad in [pred.iloc[:-1],pred.assign(fold=4),pred.assign(actual_wer=99),
                    pred.assign(predicted_wer=-1),pred.assign(absolute_error=99),
                    pred.assign(speaker_id='wrong'),pd.concat([pred.iloc[:-1],pred.iloc[:1]])]:
            with self.assertRaises(ValueError):
                viz.align_predictions(bad,source,assignments)
        with self.assertRaises(ValueError):
            viz.align_predictions(pred,source)

    def test_failure_examples_reproducible_and_extreme(self):
        df = self.fixture()
        a,b = viz.failure_cases(df),viz.failure_cases(df.iloc[::-1])
        pd.testing.assert_frame_equal(a,b)
        extreme = a[a.case_type=='observed_wer_above_one']
        self.assertEqual(extreme.audio_id.tolist(),['f'])
        self.assertEqual(extreme.actual_wer.iloc[0],3)
        self.assertIn('typical_absolute_error',a.case_type.tolist())

    def test_source_hash_and_smoke_subset(self):
        df = self.fixture().rename(columns={'actual_wer':'wer'})
        with TemporaryDirectory() as temp:
            path = Path(temp)/'source.csv'
            df.to_csv(path,index=False)
            ids = df.iloc[:2][viz.IDS]
            record = {'sha256':exp.sha256(path),'clips':2,'speakers':1}
            subset = viz.source_rows(path,ids,record,True)
            self.assertEqual(subset.audio_id.tolist(),['a','b'])
            with self.assertRaises(ValueError):
                viz.source_rows(path,ids,record,False)
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                viz.source_rows(path,ids,{**record,'sha256':'wrong'},True)

    def test_streamed_prediction_pairs(self):
        df = self.fixture().drop(columns=['num_words','reference_text','predicted_text'])
        other = df.assign(model='median',feature_config='constant')
        with TemporaryDirectory() as temp:
            path = Path(temp)/'predictions.csv.gz'
            pd.concat([df,other]).to_csv(path,index=False)
            result = viz.prediction_groups(path,[('ridge','all')])
            self.assertEqual(len(result[('ridge','all')]),len(df))
            with self.assertRaises(ValueError):
                viz.prediction_groups(path,[('missing','all')])

    def test_missing_feature_states_do_not_refit(self):
        data = prepare_dataset(TestFeatureEngineering().fixture())
        assignments = make_folds(data)
        with TemporaryDirectory() as temp:
            report = viz.Report(Path(temp)/'report','Development',True)
            with patch.object(viz,'transform_features',side_effect=AssertionError('unexpected transform')):
                X = viz.exploratory_features(Path(temp),data,assignments,report)
            pd.testing.assert_frame_equal(X,data.fixed)
            self.assertIn('missing',report.notes[0])

    def test_static_and_offline_interactive_artifacts(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)/'report'
            report = viz.Report(root,'Development',True)
            values = [0,.1,1,3,50]
            viz.histogram(report,'wer',{'WER':np.log1p(values)},'WER','log1p',True)
            report.html()
            for name in ['wer.png','wer.svg','wer_bins.csv','dashboard.html','manifest.json']:
                self.assertTrue((root/name).stat().st_size>0)
            self.assertEqual(pd.read_csv(root/'wer_bins.csv')['count'].sum(),len(values))
            page = (root/'dashboard.html').read_text()
            self.assertIn('PRELIMINARY SMOKE',page)
            self.assertIn('Plotly.newPlot',page)
            self.assertNotIn('<script src=',page)
            with self.assertRaises(FileExistsError):
                viz.Report(root,'Development',True)

    def test_development_only_does_not_open_evaluation(self):
        data = prepare_dataset(TestFeatureEngineering().fixture())
        assignments = make_folds(data)
        with TemporaryDirectory() as temp:
            root = Path(temp)
            assignments.to_csv(root/'fold_assignments.csv',index=False)
            run = {'smoke':True,'folds':5,'training_data':{'sha256':'source'}}
            selected = {'primary_family':'ridge','best_predictive_model':['ridge','all']}
            for name in ['run_config.json','selected_models.json']:
                (root/name).write_text('{}')
            with patch.object(viz,'check_run',return_value=(run,selected,pd.DataFrame())), \
                 patch.object(viz,'source_rows',return_value=TestFeatureEngineering().fixture()), \
                 patch.object(viz,'analysis_stage') as stage, \
                 patch.object(viz,'check_evaluation',side_effect=AssertionError('evaluation opened')):
                viz.generate(root,root/'train.csv',root/'out')
                self.assertEqual(stage.call_count,1)
                self.assertEqual(stage.call_args.args[2],'cv')
                self.assertFalse((root/'out'/'evaluation').exists())
                with self.assertRaises(ValueError):
                    viz.generate(root,root/'train.csv',root/'other',test=root/'test.csv')


if __name__ == "__main__":
    unittest.main()
