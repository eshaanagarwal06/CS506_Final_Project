# Word-level errors: Whisper base.en on LibriSpeech train-other-500

## Main findings

- Frequency is the dominant factor: the rate falls from 35.6% for words rarer than Zipf 3 to 2.7% for words at Zipf 6 or above.
- Raw error rates are higher in the top neighbour band than the bottom one in 5 of 5 frequency bands, but with frequency, letters, dictionary status, stop-word status and position controlled the logit gives: neighbour count OR 1.02 (0.87 to 1.19, interval includes 1); more frequent neighbours OR 1.13 (1.05 to 1.23, interval excludes 1); having a homophone OR 1.29 (0.95 to 1.76, interval includes 1).
- Prediction, boosting, speaker-grouped folds: confusability features lower held-out log-loss by 2.6% (gain 0.0043, CI 0.0041 to 0.0044); sound identity adds a further 1.1% (CI 0.0017 to 0.0019); sound identity beyond phone count (L+P -> L+S) 2.0%; confusability beyond sound identity (L+S -> L+C+S) 0.7% (CI 0.0011 to 0.0012).
- Prediction, boosting, word-type-grouped folds, unseen words: confusability features lower held-out log-loss by 1.3% (gain 0.0022, CI 0.0007 to 0.0038); sound identity adds a further 0.2% (CI -0.0010 to 0.0016); sound identity beyond phone count (L+P -> L+S) 0.7%; confusability beyond sound identity (L+S -> L+C+S) 0.3% (CI -0.0005 to 0.0014).
- Consonant substitutions keep manner 42% of the time (chance 23%) and place 43% (chance 29%); voicing is kept 48% (chance 48%), and 25% differ in voicing alone (chance 6%).
- Some of the highest-error words may be spelling or transcription conventions rather than acoustic mistakes; check top30_error_words.csv and top30_same_sound_substitutions.csv before reading them as hard words.

## Scope

- Data: 148,688 clips from 1,166 speakers (all speakers).
- 4,858,957 reference tokens after Whisper's English normalization; 35,883 (0.7%) are not alphabetic words (mostly numbers, because the normalizer turns spelled numbers into digits) and are excluded from every analysis below. 4,823,074 word tokens (61,379 word types) remain.
- Sanity check against the CSV: 0 clips where substitutions + deletions + insertions differ from word_errors, 0 clips where the reference token count differs from reference_words, out of 148,688.
- Words whose pronunciation could not be found at all: 0. Words that needed a g2p guess (not in CMUdict): 75,832 tokens (1.6% of words, 24,064 types).

## Frequency

- Overall word error rate (substitutions + deletions per reference word, non-number words): 5.54%.
- Words with Zipf frequency 6 or higher (the commonest words) are missed 2.70% of the time; words below Zipf 3 (rarer than one per million) 35.6%, a ratio of about 13 to 1.
- Words absent from the frequency list (mostly names and archaic forms): 80.6% (23,364 tokens).

## Neighbours and homophones

- Error rate at the lowest vs highest neighbour band within each frequency band (bands with at least 500 words): <3: 32.3% (0 neighbours) vs 60.6% (21+); 3-4: 4.8% (0 neighbours) vs 20.3% (21+); 4-5: 1.7% (0 neighbours) vs 9.0% (21+); 5-6: 0.7% (0 neighbours) vs 4.5% (21+); >=6: 0.5% (1-2 neighbours) vs 2.7% (21+).
- Logit odds ratio, neighbour count (per 1 SD of log(1+neighbours)): 1.017 (95% CI 0.873 to 1.186).
- Logit odds ratio, more frequent neighbours (per 1 SD): 1.133 (95% CI 1.045 to 1.228).
- Logit odds ratio, having a homophone: 1.290 (95% CI 0.946 to 1.760).
- Logit odds ratio, number of homophones (per 1 SD of log(1+homophones)): 0.953 (95% CI 0.825 to 1.101).
- Logit odds ratio, pronunciation variants (per 1 SD): 1.176 (95% CI 1.076 to 1.285).
- Logit fitted on 1,000,000 sampled words with frequency, length, dictionary status, stop-word status and position controlled; intervals are cluster-robust by speaker and word type (two-way). Neighbour count and length are strongly related, so see the robustness model in logit_robust_odds_ratios.csv, which adds phones and syllables.
- Robustness model odds ratios: log_density 0.980 (0.847 to 1.133); log_more_frequent_neighbours 1.109 (1.028 to 1.197); homophone_flag 1.349 (0.986 to 1.844).

## Prediction (5-fold CV, pooled out-of-fold)

Two groupings: folds grouped by speaker (validation speakers unseen, words seen) and folds grouped by word type (validation words unseen, so a model cannot memorise per-word error rates). Bootstrap clusters are speakers and word types respectively (1,000 resamples).

### Speaker-grouped

- Modelled on 4,823,074 words (all); base-rate log-loss 0.2142.
- logistic: log-loss L 0.1746, L+C 0.1738, L+S 0.1726, L+C+S 0.1720, L+P 0.1742; AUC L 0.760, L+C 0.763, L+S 0.774, L+C+S 0.775, L+P 0.762.
- boosting: log-loss L 0.1668, L+C 0.1626, L+S 0.1619, L+C+S 0.1607, L+P 0.1653; AUC L 0.803, L+C 0.812, L+S 0.814, L+C+S 0.816, L+P 0.807.
- Improvement in log-loss (positive = extended model better):
  - boosting, L -> L+C: 0.00428 (95% CI 0.00412 to 0.00445) (2.56% of control loss; interval excludes 0).
  - boosting, L -> L+S: 0.00495 (95% CI 0.00478 to 0.00514) (2.97% of control loss; interval excludes 0).
  - boosting, L+C -> L+C+S: 0.00182 (95% CI 0.00172 to 0.00193) (1.12% of control loss; interval excludes 0).
  - boosting, L+S -> L+C+S: 0.00114 (95% CI 0.00106 to 0.00123) (0.71% of control loss; interval excludes 0).
  - boosting, L+P -> L+S (extra): 0.00338 (95% CI 0.00325 to 0.00352) (2.05% of control loss; interval excludes 0).
  - logistic, L -> L+C: 0.00084 (95% CI 0.00077 to 0.00091) (0.48% of control loss; interval excludes 0).
  - logistic, L -> L+S: 0.00207 (95% CI 0.00196 to 0.00218) (1.18% of control loss; interval excludes 0).
  - logistic, L+C -> L+C+S: 0.00176 (95% CI 0.00166 to 0.00187) (1.02% of control loss; interval excludes 0).
  - logistic, L+S -> L+C+S: 0.00054 (95% CI 0.00048 to 0.00059) (0.31% of control loss; interval excludes 0).
  - logistic, L+P -> L+S (extra): 0.00167 (95% CI 0.00157 to 0.00177) (0.96% of control loss; interval excludes 0).

### Word-type-grouped

- Modelled on 4,823,074 words (all); base-rate log-loss 0.2142.
- logistic: log-loss L 0.1748, L+C 0.1742, L+S 0.1739, L+C+S 0.1736, L+P 0.1744; AUC L 0.759, L+C 0.760, L+S 0.765, L+C+S 0.765, L+P 0.760.
- boosting: log-loss L 0.1744, L+C 0.1722, L+S 0.1723, L+C+S 0.1719, L+P 0.1735; AUC L 0.747, L+C 0.761, L+S 0.759, L+C+S 0.761, L+P 0.753.
- Improvement in log-loss (positive = extended model better):
  - boosting, L -> L+C: 0.00220 (95% CI 0.00074 to 0.00383) (1.26% of control loss; interval excludes 0).
  - boosting, L -> L+S: 0.00207 (95% CI 0.00035 to 0.00348) (1.19% of control loss; interval excludes 0).
  - boosting, L+C -> L+C+S: 0.00034 (95% CI -0.00097 to 0.00156) (0.20% of control loss; interval includes 0).
  - boosting, L+S -> L+C+S: 0.00047 (95% CI -0.00045 to 0.00143) (0.27% of control loss; interval includes 0).
  - boosting, L+P -> L+S (extra): 0.00114 (95% CI -0.00051 to 0.00249) (0.66% of control loss; interval includes 0).
  - logistic, L -> L+C: 0.00060 (95% CI -0.00013 to 0.00124) (0.34% of control loss; interval includes 0).
  - logistic, L -> L+S: 0.00092 (95% CI 0.00008 to 0.00170) (0.52% of control loss; interval excludes 0).
  - logistic, L+C -> L+C+S: 0.00060 (95% CI -0.00024 to 0.00145) (0.34% of control loss; interval includes 0).
  - logistic, L+S -> L+C+S: 0.00028 (95% CI -0.00055 to 0.00095) (0.16% of control loss; interval includes 0).
  - logistic, L+P -> L+S (extra): 0.00058 (95% CI -0.00023 to 0.00135) (0.34% of control loss; interval includes 0).

## Sound confusions in substitutions

- 221,230 word substitutions with pronunciations on both sides gave 231,820 phone substitutions after Levenshtein alignment (75,152 consonant-to-consonant).
- Phone substitution kinds: consonant->consonant 32.4%, consonant->vowel 13.8%, vowel->consonant 13.6%, vowel->vowel 40.2%.
- Consonant substitutions that keep a property, observed vs chance (95% CI of the difference):
  - keep_manner: 42.0% vs 22.5% (difference +19.5 points, +19.0 to +20.1).
  - keep_place: 42.6% vs 28.7% (difference +13.9 points, +13.4 to +14.4).
  - keep_voicing: 48.4% vs 48.5% (difference -0.1 points, -0.6 to +0.5).
  - differ_only_manner: 10.0% vs 11.3% (difference -1.3 points, -1.6 to -1.0).
  - differ_only_place: 13.2% vs 9.0% (difference +4.2 points, +3.8 to +4.6).
  - differ_only_voicing: 25.1% vs 6.0% (difference +19.0 points, +18.5 to +19.6).
  - differ_in_exactly_one: 48.2% vs 26.3% (difference +21.9 points, +21.4 to +22.4).
- Distance between reference and hypothesis pronunciations over all substitutions with both pronunciations (first CMUdict pronunciation or g2p; speaker-cluster 95% CI): identical pronunciation 9.0% (8.6 to 9.4); one phone differs 27.4% (27.0 to 27.8); two or more phones differ 63.6% (63.1 to 64.1). Identical pronunciation means phonetically right but written differently (homophones, spelling variants). Most common: knight/night, mamma/mama, too/to, katy/katie, madame/madam, there/their.

## Words and pairs

- Highest error rates among words with at least 200 occurrences: katy 100% (n=203, mostly -> katie); em 100% (n=382, mostly -> them); mamma 99% (n=291, mostly -> mama); bye 98% (n=228, mostly -> by); artagnan 95% (n=324, mostly -> artagnon); er 94% (n=244, mostly -> her); n 93% (n=216, mostly -> and); morrow 91% (n=635, mostly -> tomorrow).
- Most frequent substitutions: in -> and (1,713); a -> the (1,708); the -> a (1,643); and -> in (1,495); an -> and (805); round -> around (563); any -> anyone (543); to -> today (534).
- Most deletion-prone words: morrow 81.1%; bye 73.2%; er 64.8%; artagnan 62.0%; n 46.3%; stairs 30.5%; colored 26.0%; ha 23.4%.

## Method notes and limits

- Insertions cannot be tied to a reference word; they are counted per clip only, and words are scored against the normalized reference, so some "errors" are spelling or number-format differences that survive normalization.
- Word frequency comes from wordfreq (external text), not from LibriSpeech. Neighbours are searched in CMUdict (first pronunciation, stress removed); out-of-dictionary words use g2p pronunciations against the same lexicon. Neighbour counts of rare names are therefore noisy.
- Intervals: speaker-cluster bootstrap (1,000 resamples) for rates, model deltas and consonant-similarity shares; Wilson intervals for the per-word tables; two-way (speaker and word type) cluster-robust standard errors for the logit.
- Read-aloud audiobook speech only; one model (base.en). Associations are not causes: neighbour count and word length are strongly related, and frequency is linear in the logit, so some nonlinearity can leak into the confusability terms. The boosting comparison guards against that.

## Run

- Command: `python src/word_errors.py --train data/release/train-other-500_base.en_results.csv --output-dir results/words --derived-dir data/derived --n-jobs 4 --reuse-table`
- Run time: 33.0 minutes (wall clock) for the speaker-grouped analysis.
- Word-type-grouped CV: 15.7 minutes.
