# Review round 1 (cold review of study/integrated, 0e166a6..73d00e6)

Reviewer: independent reviewer who did not write the code. Read-only except this file. Scratch outputs went to the session scratchpad, never into the repo.

Counts: 1 MAJOR, 6 MINOR, 14 NITPICK.

---

## MAJOR

### M1. Whisper's confidence score is computed one way in training and another way in test

- Files: `src/collect_data.py:275-280` (test-other collector), versus the legacy train-other-500 transcripts in `data/release/train-other-500_base.en_results.csv`. Affects Q3 (`src/estimate_wer.py`), the Q4 transfer rows, and README lines 34, 52, 102, 131, plus `results/estimation/SUMMARY.md:37`.
- What is wrong: the new collector stores `avg_logprob` as the plain mean of Whisper's per-segment `avg_logprob` values. The training CSV's `avg_logprob` is, by strong evidence, the duration-weighted mean of the segments, produced by the October tool `transcribe_selection.py` (commit 01fbd7d, function `average_logprob`: "Average the emitted segments by speech duration, not by segment count"). The two agree only for clips with a single segment. The Q3 model is trained on one definition and scored on the other, and avg_logprob is the second most important feature on test (permutation importance 0.046 MAE). Nothing in the README, DECISIONS (D4, D10) or the estimation SUMMARY discloses this; the SUMMARY attributes any avg_logprob difference to the sampler seed only.
- A related provenance claim is also likely wrong. README line 131 says the new collector "also fixes the random seed Whisper uses when it retries difficult clips", implying the old run did not. The October tool also used a fixed per-clip seed (`506 + SHA256(audio_id)`), just a different one.
- Evidence: 3,000 clips from the October confidence study (commit fca46ef, `results/confidence/{development_1000,development_2000,confirmation_1000}.csv`, metadata field `"confidence": "duration-weighted segment avg_logprob"`) are also in the training CSV. Their predicted text matches in 3,000 of 3,000 rows and their avg_logprob matches to the last digit in 3,000 of 3,000 rows (max absolute difference 0.0). Those rows have ordinary `processing_seconds` and are spread through the file (row 2 to row 147,967), so they were transcribed afresh in November, not copied. Bit-identical text and confidence on fresh runs, including any temperature-fallback clips, points to the same tool, seed rule and confidence formula. The November collector itself is not in the repository, so this cannot be confirmed from code.
- Why it matters: the Q3 test comparison, the "all models underestimate test-other (10.9% vs 13.4%) because it is harder" explanation, and the tiny.en/small.en transfer all apply a model to a feature whose definition shifted. The direction and size of the effect are unknown (it depends on how many test clips produced two or more segments). The headline ranking may well survive, but as written the report says train and test were made the same way.
- Suggested fix, best first: (a) on the GPU, re-run test-other for base.en (and tiny.en, small.en) saving each segment's start, end and avg_logprob, or the duration-weighted mean directly; at the measured 0.35 s per clip that is about 17 minutes per model. Then rerun `make reproduce-estimation` and the Q4 transfer. A quicker check first: transcribe the 3,000 October clips with `collect_data.py` and compare its avg_logprob with the CSV; rows that differ are the multi-segment clips and show the size of the gap. (b) If there is no time, disclose it plainly in README Limitations, D4/D10 and the estimation SUMMARY, and soften the underestimation explanation and the seed sentence.

---

## MINOR

### m1. "Usually keeps the manner and place" is false

- File: `README.md:13`.
- What is wrong: the short answer says that when Whisper swaps a consonant "it usually keeps the manner and place of articulation". The results say manner is kept 42.0% of the time and place 42.6%, both under half. The real finding is "far more often than chance (23% and 29%)", which line 86 states correctly.
- Evidence: `results/words/consonant_similarity_vs_chance.csv`, rows keep_manner 0.420 vs 0.225 and keep_place 0.426 vs 0.287.
- Fix: "it keeps the manner and place of articulation far more often than chance would (42% vs 23%, 43% vs 29%)".

### m2. "Holds even for words the model never saw in training" is ambiguous and stronger than the test

- File: `README.md:13`, also `README.md:82`.
- What is wrong: (1) In the short answer the only model in view is Whisper, so a reader will think "words Whisper never saw in training". The held-out words are unseen by the gradient-boosting error predictor, not by Whisper, whose training data is unknown. (2) The word-type-grouped test adds the whole confusability group at once (neighbour count, more-frequent neighbours, homophone flag, homophone count, pronunciation variants). It shows the group helps on unseen words; it cannot say that each of the three named properties does. The group gain could come mostly from pronunciation variants, which is high for exactly the function words behind the commonest swaps (in/and, a/the). (3) Only boosting shows it: logistic L to L+C under word-type folds is 0.00060 with interval -0.00013 to 0.00124, which includes zero.
- Evidence: `results/words/model_deltas.csv`, word_type rows; `results/words/SUMMARY.md:61-65`.
- Fix: "and together these measures still improve predictions for words the error model never saw during fitting (boosting; the logistic version is not significant)". If there is time, run the word-type CV with each C feature added alone to attribute the gain.

### m3. The homophone odds ratio is read as if the homophone count were not in the model

- Files: `README.md:77`, `README.md:17` and `README.md:120`; `src/word_errors.py:1289-1291` (terms include both `homophone_flag` and `log_homophones`).
- What is wrong: the logit contains both "has a homophone" (OR 1.29) and "log(1 + number of homophones)" (OR 0.953 per SD, SD 0.625). A word with no homophone has both at zero, so 1.29 alone is not "the effect of having a homophone". For a word with one homophone the combined effect is exp(0.2549 - 0.04777 x 0.693/0.625) = 1.22; with two homophones 1.19. On test-other (Q4) the same combination gives about 0.99 (tiny.en), 1.04 (base.en) and 1.10 (small.en), and no homophone interval excludes 1, so the short answer "the word-level patterns from Q2 have nearly the same size for all three models" holds for frequency, more-common neighbours and variants, not for homophones.
- Evidence: `results/words/logit_odds_ratios.csv` (coef 0.25486, -0.04777, sd 0.62469); `results/cross_model/logit_odds_ratios_by_model.csv`.
- Fix: report the combined effect for one homophone ("about 22% higher odds"), or drop `log_homophones` from the main logit and keep it in the robustness model. In Q4, say the homophone effect is not detectable on the 33-speaker test set.

### m4. The Q3 headline claims more than was tested

- File: `README.md:15` ("better than anything computed from the correct transcript"); also the summary figure title.
- What is wrong: only one reference-side predictor was compared (length, rarity, coverage; Q1's 76-feature set scores the same). "Anything" is a universal claim. Also, the README's specific claim that confidence plus clip length alone beats the reference features has no paired test in the results; the planned comparisons only test `hypothesis_all`.
- Evidence: I ran `experiments.paired_statistics` on `results/estimation/test_predictions.csv.gz`: reference_text to confidence_only, delta MAE 0.0099, 95% interval 0.0033 to 0.0171, sign-flip p = 0.0054. So the narrower claim holds and can be reported.
- Fix: "better than the reference-transcript features we tried (length, word rarity, dictionary coverage, and the 68 phonetic features)", and add the confidence-only comparison to `COMPARISONS` in `src/estimate_wer.py:44`.

### m5. `make reproduce` is not diff-clean, and it deletes hand-written text

- Files: `README.md:146`, `Makefile:204-221`, `src/estimate_wer.py:529-583`, `results/estimation/SUMMARY.md:91-100`.
- What is wrong: the README says `make reproduce` overwrites the committed results "so `git status` afterwards shows any difference". In practice: (1) `write_summary` regenerates `results/estimation/SUMMARY.md` without the "Plain-English reading (written by hand after the run)" section, so reproduction silently deletes it. (2) Q1 is rebuilt into `results/experiments/repro` and `results/visualizations/repro`, not over `study_v1`, so there is nothing for git to compare. (3) Many files change on every run even when results are identical: gzip headers carry a timestamp (`results/estimation/test_predictions.csv.gz` header mtime 2026-12-05 12:27:50), SVGs from `word_errors._save` (`src/word_errors.py:475`) and `estimate_wer.save_figure` (`src/estimate_wer.py:415`) embed `<dc:date>`, SUMMARY "Command:" lines hold absolute Windows paths to `data/raw/legacy`, and run times and `results/cross_model/run.json` seconds change. A grader running the documented check will see a wall of diffs.
- Fix: move the hand-written reading into README or a separate `READING.md`; pass `metadata={'Date': None}` in the two SVG writers (as cross_model.py already does); write gzip with `compression={'method': 'gzip', 'mtime': 0}`; print the command with repo-relative paths; and either set `REPRO_ID=study_v1`-style comparison instructions or state in the README that Q1 goes to `repro/` and should be compared with `study_v1/` by eye.

### m6. The new study scripts have no end-to-end test, and key logic is untested

- Files: `tests/test_words.py`, `tests/test_estimate.py`, `tests/test_cross_model.py`; CI `.github/workflows/ci.yml`.
- What is wrong: CI's `make smoke` covers only the old pipeline. None of `word_errors.main`, `estimate_wer.main`, `word_cross_model.main` or `report_figures.main` is run on a tiny synthetic input, so a broken argument or column name would only show up in a 40-minute run. Untested pieces that the results rest on: `estimate_wer.build_matrices` (that the logprob median and reference-feature state come from training rows only), `word_type_features` (more-frequent neighbours, variants, homophones on a toy lexicon), the frequency banding in `descriptives`, `report_figures.load`'s mismatch check, and `word_cross_model.check_aligned`.
- Fix: one smoke test per script on a 6-speaker synthetic CSV (the `--max-speakers` and `--skip-models` flags already exist), plus a test that changing test-set rows does not change the fitted state in `build_matrices`.

---

## NITPICK

1. **"Coverage added another 3.8%"** (`README.md:62`). It is 3.8% of the text-only MAE (3.4 points of the median MAE). Read after "10.0% better than the median" it sums to 13.8%, but the total is 13.4% (line 11 says 13%). Say "a further 3.4 points, 13.4% in total".
2. **Odds-ratio units** (`README.md:76-78`, `120`). The sound-alike and variant ORs are per standard deviation of log(1 + count) or of the count; the Q4 frequency ORs (0.33, 0.31, 0.30) are per SD of Zipf, about 1.44 units, i.e. roughly a 28-fold change in frequency. Without the unit, "0.33" reads like a per-unit effect.
3. **Median is not the best constant on test-other** (`README.md:46`). The training mean scores 0.1178 against the median's 0.1205 on test, so "better than the median" percentages are a little generous (Q3 hypothesis_all: 24% vs median, 22% vs mean). D8 notes this; the README does not.
4. **CV p-values in the Q3 SUMMARY** (`src/estimate_wer.py:398`, `results/estimation/SUMMARY.md:30-33`). `compare` runs the sign-flip test on out-of-fold CV predictions. The team's own `experiments.compare_predictions` deliberately withholds p-values there because fold models share training data. Use `n_perm=0` for CV.
5. **Triage interval is lopsided for the reference-text bar** (0.371, interval 0.329 to 0.453). 56 clips tie at WER exactly 1/3 for the last worst-10% slot, and bootstrap resamples cut that tie block in different places. The point estimates are robust (random tie-breaking gives 0.371 to 0.374 and 0.497 to 0.500), so only the interval is affected. Consider a tie-averaged precision.
6. **Word-type-grouped intervals ignore speakers** (`src/word_errors.py:1343`). The bootstrap resamples word types only; errors are also correlated within speakers. A two-way (word type by speaker) bootstrap would be more honest; the "excludes zero" call for C (lower bound 0.00074) is the one that could move.
7. **"Function word" is sklearn's stop-word list** (`src/word_errors.py:285`), which includes content words such as fire, bill, system, found, full, side, top, show, hundred and serious. Call it "stop word" or use a real function-word list.
8. **`reproduce-summary` forces the full Q1 CV** (`Makefile:220`), although `.gitignore:64` says the frozen predictions are kept so the figure "rebuilds without a 25-minute CV". `report_figures.py` defaults to `study_v1`; the Makefile passes `repro`. Add a target that uses the committed `study_v1` predictions.
9. **Recorded code hashes only verify on a Windows CRLF checkout.** `collector_sha256` in the test-other manifests (ff4891...) and `experiments_sha256`, `features_sha256`, `visualize_sha256` in `study_v1` equal the CRLF working copies; the git blobs hash to bc8879..., 3b4936..., c158b2..., 41b1d3... Nothing breaks (`verify_collection` checks only the format), but a grader on Linux cannot confirm provenance. Hash LF-normalised text, or note it.
10. **Which split is which** (`README.md:70`, `117`). Q2's "5.5% of words" is train-other-500; Q4's per-word base.en rate on test-other is 9.1%, and the Data section's 13.4% is the mean clip WER while Q4's 10.7% is corpus WER. Name the split and the WER kind each time.
11. **Reproduction instructions** (`README.md:139`, `146`). The Windows activation line (`.venv\Scripts\activate`) is the cmd form, but the README then says to run make from Git Bash, where it is `source .venv/Scripts/activate`. `make` with no target prints help that does not mention `test` or the `reproduce` targets. The presentation-video link (`README.md:5`) is still a placeholder.
12. **Generated text that is not data-driven.** `src/word_errors.py:1180` prints "added in a second run with --reuse-table --reuse-models" on every fresh run; `findings()` hard-codes "voicing is kept no more than chance" and the mamma/katy examples regardless of the numbers.
13. **Summary figure title** says "Whisper's own confidence predicts its errors better", but the green bar is output text plus confidence plus length; there is no confidence-only bar although the README table has one. Methods line 52 also calls avg_logprob "the average log-probability it gives its own words"; it is a per-token average per segment, then averaged over segments (see M1).
14. **Smaller wording points.** Line 15 "This works in deployment": the estimator still needs labelled in-domain training data and underestimates mean WER by 2.5 points on harder data; "ranks clips usefully" is safer. Line 44 implies the four leave-one-group-out sets were run for all families; they were run for the selected family only. Line 86 "Whisper heard the sounds correctly" is an inference from dictionary pronunciations. `word_type_features` accepts a `cmu` argument but always takes pronunciations from the real CMUdict through `preprocess_data.pronounce_word` (`src/word_errors.py:273`), which would mislead a test that injects a toy dictionary.

---

## What I checked and found correct

- **No speaker or clip overlap** between train-other-500 and test-other for any of the three model files (0 speakers, 0 audio IDs). `require_disjoint` is called before every test evaluation.
- **Data facts in the README**: 148,688 clips, 1,166 speakers, 496.9 hours, mean clip WER 7.47%; test-other 2,939 clips, 33 speakers, 5.34 hours, mean clip WER 13.40% (base.en).
- **Byte-exact release data**: the git blobs of the three test-other CSVs hash to the SHA-256 in their manifests; `-text` keeps them CRLF on every OS. The legacy CSV used for the committed Q2/Q3 runs (`data/raw/legacy`) equals the release CSV after removing CR characters.
- **Q3 leakage**: hypothesis features read only `predicted_text`, `avg_logprob`, `audio_seconds`; the logprob fill value comes from training rows; reference features are fitted inside training folds and, for test, on training data only. No test statistic reaches a model. Clips are aligned by audio_id with a WER cross-check. The reference-text configuration reproduces Q1's test MAE exactly (0.104365).
- **Q1 numbers**: every figure in README lines 11, 60 and 62 matches `cv_summary.csv`, `cv_comparisons.csv` and `test_comparisons.csv` (HGB family choice, 0.0552 vs 0.0608, delta 0.00002 with -0.00011 to 0.00015, phonetic-only 0.0616, other families +0.18% to +0.75%, test delta 0.00006 with -0.0017 to 0.0019, p 0.95).
- **Q2 numbers**: recomputed frequency bands from `error_by_frequency.csv` (2.70%, 35.6%, ratio 13.2, OOV 80.6%, overall 5.54%); OR table and consonant shares match the README.
- **Consonant chance baseline**: recomputed independently from `consonant_confusion_matrix.csv` under three chance models (hypothesis marginal excluding the reference, uniform over the other 23, renormalised independence). Results: manner 0.225/0.216/0.224, place 0.287/0.157/0.279, voicing-only 0.060/0.031/0.058. The code's formula is right and the conclusion is robust to the choice.
- **Bootstrap unit for consonant shares**: on a 150-speaker subset, a word-pair cluster bootstrap gives standard errors 0.86 to 1.05 times the speaker bootstrap's, so the speaker intervals are not too narrow.
- **Q3 numbers**: README table, percentages, 0.013 (0.007 to 0.020, p 0.0002), speaker correlation 0.92, clip correlation 0.61, triage 50% and 37%, means 10.9% and 13.4%, transfer MAEs all match the CSVs.
- **Q4 reproduction**: reran `src/cross_model.py --skip-transfer` and `src/word_cross_model.py` into scratch; all compared CSVs (error_summary, agreement, paired_reduction, word_error_rates, error_overlap, logit_odds_ratios_by_model, error_by_frequency_by_model, top20, sanity_check) are identical to the committed ones. README Q4 numbers match. Worst-10% overlap moves at most 1.5 points under random tie-breaking.
- **Statistics plumbing**: paired sign-flip tests and bootstraps resample speakers, not clips; clip pairing everywhere is by audio_id with checks (report_figures, cross_model, word_cross_model, estimate_wer).
- **Tests and environment**: 104 tests pass in about 6 seconds on Windows; `pip check` is clean; whisper and numba import with the pinned numpy 2.5.4. The collector and preprocessing changes (precision option, fsync handle, predict-only g2p) look correct and are tested.

## Not checked

- The full `make reproduce` (running in the other checkout) and the full Q2/Q3 reruns.
- CI on Ubuntu (not run here). By reading, the new tests need nothing beyond requirements.txt plus pyarrow, which `datasets` pulls in.
- Whether Goldwater, Jurafsky and Manning (2010) report the more-frequent-neighbour effect specifically (README line 80).
