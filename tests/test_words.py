import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from word_errors import (CONSONANT_ORDER, NeighbourIndex, align_clip, align_phones,
                         paired_loss_delta, similarity_vs_chance, wilson)


class TestWordAlignment(unittest.TestCase):
    def test_substitution_deletion_and_insertion(self):
        tokens, status, hyp, n_ins = align_clip('the cat sat on the mat', 'the dog sat the mat now')
        self.assertEqual(tokens, ['the', 'cat', 'sat', 'on', 'the', 'mat'])
        self.assertEqual(status, [0, 1, 0, 2, 0, 0])
        self.assertEqual(hyp[1], 'dog')
        self.assertEqual(n_ins, 1)

    def test_insertion_is_not_attributed(self):
        tokens, status, hyp, n_ins = align_clip('a b c', 'a x b c')
        self.assertEqual(status, [0, 0, 0])
        self.assertEqual(n_ins, 1)

    def test_empty_hypothesis_deletes_everything(self):
        _, status, _, n_ins = align_clip('one two', '')
        self.assertEqual(status, [2, 2])
        self.assertEqual(n_ins, 0)

    def test_counts_add_up(self):
        tokens, status, _, n_ins = align_clip('a b c d e', 'a x c e f g')
        self.assertEqual(len(tokens), 5)
        self.assertEqual(status.count(1) + status.count(2) + n_ins, 4)


class TestNeighbours(unittest.TestCase):
    def setUp(self):
        self.lex = {'cat': ('K', 'AE', 'T'), 'bat': ('B', 'AE', 'T'), 'at': ('AE', 'T'),
                    'cast': ('K', 'AE', 'S', 'T'), 'kat': ('K', 'AE', 'T'),
                    'dog': ('D', 'AO', 'G'), 'cut': ('K', 'AH', 'T'), 'scat': ('S', 'K', 'AE', 'T')}
        self.index = NeighbourIndex(self.lex)

    def test_neighbours_of_cat(self):
        # substitution: bat, cut; deletion: at; insertion: cast, scat. kat is a homophone.
        self.assertEqual(self.index.neighbours(self.lex['cat']), {'bat', 'cut', 'at', 'cast', 'scat'})

    def test_homophones(self):
        self.assertEqual(self.index.homophones('cat', self.lex['cat']), 1)
        self.assertEqual(self.index.homophones('dog', self.lex['dog']), 0)
        # a word outside the lexicon with the same sounds counts both lexicon words
        self.assertEqual(self.index.homophones('katt', self.lex['cat']), 2)

    def test_isolated_word_has_no_neighbours(self):
        self.assertEqual(self.index.neighbours(self.lex['dog']), set())

    def test_no_double_counting_for_repeated_phones(self):
        index = NeighbourIndex({'aa': ('AA', 'AA'), 'a': ('AA',)})
        self.assertEqual(index.neighbours(('AA', 'AA')), {'a'})


class TestPhoneAlignment(unittest.TestCase):
    def test_substitution(self):
        ops = align_phones(['K', 'AE', 'T'], ['B', 'AE', 'T'])
        self.assertEqual(ops, [('sub', 'K', 'B'), ('match', 'AE', 'AE'), ('match', 'T', 'T')])

    def test_deletion_and_insertion(self):
        self.assertEqual([o for o in align_phones(['K', 'AE', 'T'], ['K', 'T']) if o[0] != 'match'],
                         [('del', 'AE', '')])
        self.assertEqual([o for o in align_phones(['K', 'T'], ['K', 'AE', 'T']) if o[0] != 'match'],
                         [('ins', '', 'AE')])

    def test_deterministic_ties(self):
        a = align_phones(['S', 'T'], ['T', 'S'])
        self.assertEqual(a, align_phones(['S', 'T'], ['T', 'S']))
        self.assertEqual(sum(op != 'match' for op, _, _ in a), 2)


class TestSimilarityChance(unittest.TestCase):
    def test_toy_chance_formula(self):
        # Events: P->B (x3), B->P (x1). Hypothesis marginal q(B)=3/4, q(P)=1/4.
        # P->B: only h=B possible, so chance of keeping manner (both stops) is 1.
        sim = similarity_vs_chance({('P', 'B'): 3, ('B', 'P'): 1})
        obs, chance = sim['keep_manner']
        self.assertAlmostEqual(obs, 1.0)
        self.assertAlmostEqual(chance, 1.0)
        # only-voicing differs: also certain here
        self.assertAlmostEqual(sim['differ_only_voicing'][0], 1.0)

    def test_chance_below_observed_when_confusions_are_similar(self):
        # P->B keeps manner; P->M does not. q(B)=1/2, q(M)=1/2.
        sim = similarity_vs_chance({('P', 'B'): 1, ('P', 'M'): 1})
        self.assertAlmostEqual(sim['keep_manner'][0], 0.5)
        # chance for r=P: h in {B, M}, q(B)/(1-q(P))=1/2 each; only B keeps manner
        self.assertAlmostEqual(sim['keep_manner'][1], 0.5)
        sim = similarity_vs_chance({('P', 'B'): 3, ('P', 'M'): 1, ('S', 'Z'): 3, ('S', 'N'): 1})
        self.assertAlmostEqual(sim['keep_manner'][0], 0.75)
        # q: B 3/8, M 1/8, Z 3/8, N 1/8. For r=P (1-q(P)=1): manner shared with B only -> 3/8.
        # For r=S: shared with Z only -> 3/8. Average 3/8.
        self.assertAlmostEqual(sim['keep_manner'][1], 3 / 8)

    def test_features_cover_all_consonants(self):
        self.assertEqual(len(CONSONANT_ORDER), 24)


class TestStatistics(unittest.TestCase):
    def test_wilson_contains_rate(self):
        lo, hi = wilson(10, 100)
        self.assertTrue(lo < 0.1 < hi)

    def test_paired_delta_positive_when_extended_better(self):
        speakers = np.repeat(np.arange(20), 10)
        control = np.full(200, 0.5)
        extended = np.full(200, 0.4)
        delta, lo, hi = paired_loss_delta(speakers, control, extended, n_boot=100)
        self.assertAlmostEqual(delta, 0.1)
        self.assertGreater(lo, 0)


class TestCrossModel(unittest.TestCase):
    def test_conditional_probability(self):
        from word_cross_model import cond_prob
        from word_errors import boot_weights
        spk = np.repeat(np.arange(4), 5)
        a = np.array([True, True, False, False, False] * 4)
        b = np.array([True, False, False, False, False] * 4)
        p, lo, hi = cond_prob(a, b, spk, boot_weights(4, 50))
        self.assertAlmostEqual(p, 0.5)
        self.assertTrue(lo <= p <= hi)


class TestFitLogit(unittest.TestCase):
    def test_two_way_clustering_and_combined_homophone_row(self):
        import pandas as pd
        import word_errors as we
        rng = np.random.default_rng(0)
        n, types = 4000, 200
        word = rng.integers(0, types, n)
        flag = (word % 3 == 0).astype(float)
        count = np.where(flag == 1, np.log1p(1 + word % 2), 0.0)
        zipf = (word % 7).astype(float)
        logit = -2 + 0.4 * flag - 0.2 * zipf
        y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(float)
        X = pd.DataFrame({'zipf': zipf, 'homophone_flag': flag, 'log_homophones': count})
        terms, std = ['zipf', 'homophone_flag', 'log_homophones'], ['zipf', 'log_homophones']
        speakers = rng.integers(0, 40, n)
        one, _ = we.fit_logit(X, y, speakers, terms, std)
        two, _ = we.fit_logit(X, y, speakers, terms, std, word)
        one, two = one.set_index('term'), two.set_index('term')
        self.assertIn('one_homophone_combined', two.index)
        self.assertAlmostEqual(one.loc['zipf', 'odds_ratio'], two.loc['zipf', 'odds_ratio'])  # same estimates
        width = lambda t, r: np.log(t.loc[r, 'ci_high'] / t.loc[r, 'ci_low'])
        self.assertGreater(width(two, 'homophone_flag'), width(one, 'homophone_flag'))  # per-word property: wider
        sd = X['log_homophones'].std()
        expected = np.exp(two.loc['homophone_flag', 'coef'] + two.loc['log_homophones', 'coef'] * np.log(2) / sd)
        self.assertAlmostEqual(two.loc['one_homophone_combined', 'odds_ratio'], expected)


if __name__ == '__main__':
    unittest.main()
