# Word-level errors across Whisper tiny.en, base.en and small.en (test-other)

Same 2,939 clips and 33 speakers for every model. 52,882 reference tokens, of which 454 are non-alphabetic (digits) and excluded, leaving 52,428 words. Sanity check against the CSVs: 0 error-count and 0 word-count mismatches across all three files. A word error is a substitution or a deletion of that reference word.

## Error rate per word

- tiny.en: 11.98% (95% speaker-bootstrap CI 10.49 to 13.94); substitutions 10.51%, deletions 1.47% of words.
- base.en: 9.07% (95% speaker-bootstrap CI 7.85 to 10.67); substitutions 7.87%, deletions 1.21% of words.
- small.en: 6.41% (95% speaker-bootstrap CI 5.48 to 7.55); substitutions 5.41%, deletions 1.00% of words.

## Frequency

Error rate for rare words (Zipf below 3) against common words (Zipf 6 and above): tiny.en 59.9% vs 7.0%; base.en 50.4% vs 4.9%; small.en 39.4% vs 3.1%. The full table by band is in error_by_frequency_by_model.csv.

## Which word properties matter (logit, L+C specification)

Same specification as the train-other-500 study: frequency, letters, dictionary status, function word, position, plus neighbours, more frequent neighbours, homophones and pronunciation variants. Standard errors are clustered by speaker, and there are only 33 speakers, so the intervals are rough.

- word frequency (Zipf): tiny.en 0.33 (0.29 to 0.38); base.en 0.31 (0.26 to 0.36); small.en 0.30 (0.26 to 0.35).
- letters: tiny.en 0.63 (0.58 to 0.69); base.en 0.59 (0.52 to 0.67); small.en 0.55 (0.48 to 0.64).
- log(1 + neighbours): tiny.en 1.01 (0.91 to 1.13); base.en 1.00 (0.87 to 1.15); small.en 1.00 (0.85 to 1.19).
- log(1 + more frequent neighbours): tiny.en 1.17 (1.11 to 1.24); base.en 1.16 (1.10 to 1.23); small.en 1.15 (1.07 to 1.23).
- has a homophone: tiny.en 1.15 (0.95 to 1.40); base.en 1.21 (0.98 to 1.50); small.en 1.18 (0.92 to 1.50).
- pronunciation variants: tiny.en 1.13 (1.09 to 1.18); base.en 1.18 (1.13 to 1.24); small.en 1.18 (1.13 to 1.24).

## Do the models fail on the same words?

- Given tiny.en is wrong on a word, base.en is wrong 60.9% of the time (CI 58.5 to 63.1) against 9.1% overall, a lift of 6.7x. Reverse direction: 80.4% against 12.0%.
- Given base.en is wrong on a word, small.en is wrong 56.6% of the time (CI 54.1 to 59.0) against 6.4% overall, a lift of 8.8x. Reverse direction: 80.1% against 9.1%.
- Given tiny.en is wrong on a word, small.en is wrong 43.6% of the time (CI 41.1 to 46.2) against 6.4% overall, a lift of 6.8x. Reverse direction: 81.6% against 12.0%.
- Of base.en's word errors, small.en gets 43.4% right (CI 41.0 to 45.9). Of tiny.en's errors, base.en gets 39.1% right.
- 2,441 word tokens are wrong for all three models, out of 7,584 wrong for at least one (32%).

## Word types wrong for all three models (top 20 by count)

a (41 of 1145), the (34 of 3134), said (34 of 252), to (31 of 1444), is (29 of 722), and (26 of 1775), fauchelevent (24 of 24), in (23 of 808), one (19 of 211), brahman (17 of 19), al (15 of 16), at (14 of 279), de (14 of 18), gurr (14 of 14), any (13 of 76), dickie (13 of 23), i (12 of 938), an (12 of 125), he (11 of 708), not (11 of 574).

Several of these are spelling or naming conventions rather than acoustic mistakes, so shared failure does not by itself mean the audio is hard.

## Limits

- Only 33 speakers and 52,428 words; rare-word bands are small. Models share the same decoder family and training data, so overlap is expected.
- Intervals: speaker-cluster bootstrap (1,000 resamples) for rates and overlap probabilities; cluster-robust logit.

## Run

- Command: `python src/word_cross_model.py --release-dir C:/Users/sushm/Desktop/Code/ds-proj-final-project/data/release --output-dir results/cross_model --figures-dir results/figures --n-jobs 2`
- Run time: 0.2 minutes.
