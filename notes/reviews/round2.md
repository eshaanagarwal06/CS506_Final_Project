# Review round 2 (cold review of study/integrated, 0e166a6..d92410a)

Reviewer: fresh agent, did not write the code and did not see earlier discussion. Read-only except this file. Scratch scripts and outputs are in `C:\Users\sushm\AppData\Local\Temp\claude\s\721742595457\scratchpad\review2_tmp`. Python: the shared venv312.

Counts: 2 MAJOR, 2 MINOR, 10 NITPICK.

---

## Round-1 issues

| Id | Status | Evidence |
|---|---|---|
| M1 confidence definition differs train/test | Fixed | `collect_data.average_logprob` is the same function, line for line, as `average_logprob` in `transcribe_selection.py` at 01fbd7d. All three manifests say `confidence: duration-weighted segment avg_logprob`, and `collector_sha256` equals the CRLF hash of HEAD's `collect_data.py`. Comparing the old (2c28f00) and new test-other CSVs: every column except avg_logprob and processing_seconds is identical. avg_logprob changed on 98 / 76 / 46 of 2,939 clips (tiny / base / small), matching D13's 3.3% / 2.6% / 1.6%. The seed sentence is corrected in the README (line 131) and in `data/release/README.md`. |
| m1 "usually keeps manner and place" | Fixed | README line 13 now says "far more often than chance". |
| m2 unseen-word claim ambiguous and too strong | Partly fixed | "our error-prediction model" removes the Whisper ambiguity, and line 82 gives the logistic null. But the short answer still credits each named property individually, and no per-feature attribution was run. Worse, the same unseen-word test also passes for sound identity. See MAJOR N1. |
| m3 homophone OR read without its count term | Fixed as worded | Line 77 gives the combined one-homophone effect (about 1.22, recomputed as exp(0.25486 - 0.04777 x ln2 / 0.62469) = 1.224). Q4 says the homophone effect is too uncertain to compare. The interval behind it is too narrow, though: see MAJOR N2. |
| m4 Q3 headline claims too much | Fixed | Line 15 names the features compared. `COMPARISONS` now includes reference_text vs confidence_only: 0.0098 (0.0032 to 0.0171, p = 0.0058) in `results/estimation/test_comparisons.csv`. |
| m5 `make reproduce` not diff-clean | Partly fixed | Fixed: gzip `mtime: 0`, `metadata={'Date': None}` in SVGs, no hand-written section in the estimation SUMMARY, and the README now says Q1 goes to `repro/`. Still open: SVG element IDs are random, so every committed SVG changes on every run; `results/words/SUMMARY.md` was edited by hand and the code no longer produces it; the absolute path is still there. See MINOR N3. |
| m6 no end-to-end tests | Fixed | `tests/test_study_smoke.py` runs `main` of word_errors, estimate_wer, word_cross_model, cross_model and report_figures on synthetic data. It also tests build_matrices with a spy on `fit_features` (validation rows changed, training state unchanged, with a control that does change), toy-lexicon word-type features, both frequency bandings, `check_aligned` and `report_figures.load`. 134 tests pass in 37 s on Windows. CI's `make check` runs them. |
| Nitpicks 1-14 | Mostly fixed | Fixed: 1, 2, 3, 4, 8, 12, 13, 14, and most of 10 and 11. 9 is disclosed in `data/release/README.md` (hash a CRLF copy). Still open: 5 (lopsided triage interval), 6 (disclosed in Limitations, not fixed) and the video placeholder in 11. |

---

## New issues

### N1. MAJOR: The data do not show that confusability matters and sound identity does not; the word-type test is one-sided

- Files: `README.md:13` ("Which sounds a word contains adds nothing detectable"), `README.md:66` (section title "not sound content"), `README.md:82`; `notes/DECISIONS.md` D9; `src/word_errors.py:778` (list of comparisons).
- What is wrong: the README reads the word-type-grouped CV as "confusability (C) helps on unseen words, sound identity (S) does not". The code only tests S beyond C (`L+C -> L+C+S`). It never tests C beyond S, and S on its own passes exactly the test that C passes:
  - Boosting, word-type folds: L -> L+C gains 0.00220 (1.26%, interval 0.00074 to 0.00383). L -> L+S gains 0.00207 (1.19%, interval 0.00035 to 0.00348). Both intervals exclude zero, and the two gains are about the same.
  - From `model_metrics.csv`, L+S -> L+C+S gains 0.17232 - 0.17185 = 0.00047 (0.27%). That is no bigger than the 0.20% for L+C -> L+C+S that the README calls "nothing". So each group adds about as little beyond the other. They carry overlapping information, which is expected because every C feature is computed from the pronunciation.
  - Logistic, word-type folds: S alone is significant (L -> L+S 0.00092, interval 0.00008 to 0.00170), and C alone is not (L -> L+C 0.00060, interval -0.00013 to 0.00124).
  - The "memorisation" story at line 82 applies to C too. C's gain halves from 2.6% (speaker folds) to 1.3% (word-type folds), just as S's extra gain shrinks.
- Evidence: `results/words/model_deltas.csv` word_type rows; `results/words/model_metrics.csv` word_type rows, configs L+S and L+C+S.
- Why it matters: this is the Q2 headline, and it is repeated in the short answer and in D9. The logit (the sound-content terms are not in it) and the boosting test cannot tell "more-common competitor" apart from "which sounds the word has".
- Suggested fix: add `('L+S', 'L+C+S')` and `('L+P', 'L+P+C')` to `comparisons`, plus an `L+P+C` config (one word-type CV run, about 16 minutes). Then report it symmetrically. If C beyond S stays inside noise, rewrite to: "Sound-based measures as a group help on unseen words; confusability and sound content overlap, and neither adds detectably beyond the other." Drop "Which sounds a word contains adds nothing detectable" and the "not sound content" title.

### N2. MAJOR: Word-level logit intervals ignore that errors cluster by word type; the homophone effect is not significant once they don't

- Files: `src/word_errors.py:800` (`cov_type='cluster', cov_kwds={'groups': speakers}`), also `src/word_cross_model.py` (same `fit_logit`). Affects `README.md:13`, `:76-80`, `:17`/`:120`, `results/words/SUMMARY.md`, D9.
- What is wrong: neighbours, more-frequent neighbours, homophones and variants are properties of the word type. Each type appears thousands of times, and its tokens' errors are strongly correlated. The 10 commonest types are 24% of the 4.8 million tokens. Clustering only by speaker treats every token of "to" as independent evidence about word-type properties, so the intervals for those terms are far too narrow. I refitted the identical model (same 1,000,000-row sample, seed 42, same standardisation; the point estimates match the committed CSV to three decimals) with word-type and two-way (speaker x word type) clustering:

  | term | OR | speaker-clustered CI (reported) | two-way CI |
  |---|---|---|---|
  | log(1 + more frequent neighbours) | 1.133 | 1.115 to 1.151 | 1.045 to 1.228 |
  | pronunciation variants | 1.176 | 1.161 to 1.191 | 1.076 to 1.285 |
  | has a homophone | 1.290 | 1.230 to 1.354 | 0.946 to 1.760 |
  | one homophone, combined (flag + count term) | 1.224 | 1.186 to 1.263 | 0.997 to 1.502 |
  | log(1 + neighbours) | 1.017 | 0.991 to 1.044 | 0.873 to 1.186 |
  | stop word | 1.170 | 1.126 to 1.216 | 0.979 to 1.399 |

  More-frequent neighbours and variants survive. The homophone effect, which the short answer lists as one of three established risk factors, does not, and neither does the stop-word effect. "No effect" for plain neighbour count becomes "not detectable, wide interval".
- Evidence: `review2_tmp/logit_cluster.py`, which reads the word table from `ds-proj-wt-words/data/derived` read-only. Run time about 10 s.
- Suggested fix: in `fit_logit` pass `groups=np.column_stack([speakers, word_codes])` (statsmodels supports two-way clustering) and regenerate the Q2 and Q4 odds tables and figures. Rewrite the homophone claim as "a homophone may raise the odds (about 22%), but the interval includes no effect". The Q4 cross-model logit has the same flaw with only 33 speaker clusters, so its homophone statement can stay as "too uncertain".

### N3. MINOR: `make reproduce` still produces diffs unrelated to results, and one committed summary is not program output

- Files: `src/report_figures.py:96`, `src/cross_model.py:192`, `src/word_errors.py:478`, `src/estimate_wer.py:419`; `results/words/SUMMARY.md`; `README.md:147`.
- What is wrong:
  1. Matplotlib gives SVG elements random IDs unless `svg.hashsalt` is set (`src/visualize.py:37` sets it; the new scripts don't). Every committed SVG in `results/figures/` (about 20) therefore changes on every run.
  2. `results/words/SUMMARY.md` was edited by hand in 2c28f00 and HEAD's code does not produce it. The code prints "function-word status" (`src/word_errors.py:1035`, `:1113`) where the file says "stop-word status". It also never prints the file's last line, "(added in a second run with --reuse-table --reuse-models)".
  3. That SUMMARY and `run_info.json` still hold the absolute path `C:/Users/sushm/.../data/raw/legacy/...`.
  
  The README promises only "a few files record run times or the command line".
- Evidence: `python src/report_figures.py --output <scratch>` gives a CSV identical to the committed one and a byte-identical PNG, but the SVG differs: `diff` shows only `clip-path="url(#p85384bf854)"` vs `#p92508d858b` and `<path id="m7c963c7dc3">` vs `m641a830735`.
- Fix: `plt.rcParams['svg.hashsalt'] = 'cs506'` in each script, or in `word_errors._style` plus the other three. Regenerate `results/words/SUMMARY.md` from the code, or change the code to match. Write repo-relative paths into the command line.

### N4. MINOR: The Q3 headline "the estimator that never sees the transcript beats the one that does" holds only for gradient boosting, and the README does not say so

- File: `README.md:102`, `README.md:15`.
- What is wrong: with the secondary model family, ridge, which the same run fits and reports, output plus confidence does not beat the reference-text features: delta 0.0024, interval -0.0036 to 0.0086, p = 0.46. Ridge confidence_only even beats ridge hypothesis_all (0.0979 vs 0.1015). HGB was fixed in advance as primary, so the headline is legitimate. But a reader is not told that the result depends on the learner. The narrower claim, that confidence and length beat the reference text, holds for both (ridge: 0.0061, interval 0.0006 to 0.0120, p = 0.042).
- Evidence: `results/estimation/test_comparisons.csv`, ridge rows.
- Fix: add one sentence: "With a linear model, confidence and length still beat the reference text (p = 0.04), but adding Whisper's output text does not help."

---

## NITPICKS

1. **Stale rounding in Q3** (`README.md:102`). The primary model's speaker-level correlation is 0.9149, which rounds to 0.91, not 0.92. Its clip-level Pearson is 0.6151, which rounds to 0.62, not 0.61; `results/estimation/SUMMARY.md` itself prints 0.62. Both numbers were rounded before the D13 rerun. Recomputed from `test_predictions.csv.gz`: 0.91491 and 0.61508. Similarly at line 120: 10^1.4428 is about 28-fold, not 27.
2. **Test count** (`README.md:143`). It says "104 unit tests"; the suite now has 134.
3. **Q3 wording** (`README.md:102`). "Almost all of its advantage comes from confidence and length": 0.0098 of 0.0129 is 76%. "Output text alone is about as weak as the reference text": it is weaker (0.112 vs 0.104), and the gap is untested.
4. **"Planned" comparison** (`notes/DECISIONS.md` D13). It calls reference_text vs confidence_only "the planned comparison". The comparison was added after the round-1 reviewer had computed it on the test set, so it is post hoc. It is robust (p = 0.006), so only the label is wrong.
5. **`cross_model.transfer`** (`src/cross_model.py:131`) scores on test-other without `require_disjoint`, unlike every other test evaluation. The sets are in fact disjoint.
6. **Q1 provenance hash.** `results/experiments/study_v1/evaluation_complete.json` records the processed test file from before D13 (sha 20c1aa...). The release CSV now differs in avg_logprob, so a grader cannot reproduce that hash. Q1 never reads avg_logprob, so its results are unaffected. A one-line note in D13 would do.
7. **Training-data provenance wording** (`data/release/README.md`). It says the training CSV was made "using the October transcription tool (`transcribe_selection.py`)". That tool writes only `audio_id, speaker_id, reference_text, predicted_text, wer[, avg_logprob]` (`RESULT_COLUMNS`, line 62 at 01fbd7d). The training CSV also has chapter_id, reference_words, word_errors, audio_seconds and processing_seconds, so a modified or different program wrote it. What is shown is that its confidence formula, and very likely its seed rule, match. Say that.
8. **"function-word status"** (`README.md:74`) versus "stop word" everywhere else. Same mismatch in the code (see N3).
9. **Presentation video** (`README.md:5`) is still "link to be added".
10. **NLTK claim** (`src/preprocess_data.py` `load_g2p` docstring). "No longer depend on NLTK downloads" is true for the results. But importing `g2p_en` still calls `nltk.download` at import time when the data is missing (g2p_en/g2p.py lines 21-28), so offline machines print download errors. This is harmless.

---

## What I checked and found correct

- **M1 fix end to end** (see table): the function is identical to the legacy one, it is unit-tested, the manifests are right, only multi-segment clips changed, and transcripts, WER and S/D/I counts are byte-identical to the pre-fix files.
- **Leakage, Q3**: hypothesis features touch only `predicted_text`, `avg_logprob` and `audio_seconds`. The logprob median and the reference-feature state come from training rows (code read and smoke test inspected). `require_disjoint` runs before CV folds and before the test.
- **Q3 numbers** in the README table and text match `test_metrics.csv`, `test_comparisons.csv`, `test_practical.csv`, `transfer.csv` and `summary_clip_prediction.csv`: 0.121, 0.104, 0.095 (22%), 0.091 (24%), 0.079 (34%), delta 0.013 (0.007 to 0.020, p = 0.0002), 0.010 (0.003 to 0.017, p = 0.006), triage 50.3% vs 37.1%, means 10.9% vs 13.4%. The "two points lower against the mean" statement checks out (1.6 to 2.0 points).
- **Q4 transfer**: the Q3 estimator also beats each size's own test median, an oracle constant (tiny.en 0.110 vs 0.147, small.en 0.076 vs 0.090), so "works for the other sizes" is fair. Reference-text transfer on small.en: 0.0928 vs constant 0.0905, as stated.
- **Q4 numbers**: corpus WER 14.5 / 10.7 / 7.3%, reductions 26% (33/33) and 32% (32/33), clip Spearman 0.74 and 0.69, speaker 0.89 to 0.93, worst-10% overlap 49 to 62%, 57% vs 6.4%, frequency ORs 0.33 / 0.31 / 0.30, more-frequent-neighbour ORs 1.17 / 1.16 / 1.15.
- **Q2 numbers**: 5.54%, 2.70% vs 35.6% (recomputed from the bands: 60,619 / 170,391), OOV 80.6%, 4,823,074 tokens and 61,379 types, consonant shares 42/23, 43/29, 25/6, 9.0% same-sound, logistic word-type C gain 0.34% with its interval including zero.
- **Chance formula** in `similarity_from_matrix`: divides by 1 - q(r) correctly, and the diagonal is excluded.
- **Summary figure**: `make summary-figure` (run as `python src/report_figures.py` into scratch) reproduces `results/summary_clip_prediction.csv` exactly and the PNG byte for byte. Its Q1/Q3 alignment check is tested.
- **Decoding settings**: the legacy tool (01fbd7d) used `language="en", fp16=False` with Whisper defaults. Those match `inference_settings(False)`. `audio_seconds` is samples / 16,000 in both files (100% of rows), so the duration feature is defined the same way in both.
- **Reproducibility basics**: the committed `study_v1/test_predictions.csv.gz` is tracked. Release CSVs are `-text`, and their hashes match the manifests. Requirements pins match the venv (statsmodels 0.15.0, wordfreq 3.1.1; pyarrow comes in through datasets). The test suite leaves the worktree clean. CI's `make check` runs the new smoke tests.
- **Not checked**: the full `make reproduce` (running elsewhere), CI on Ubuntu, a word-type CV rerun for N1 (16 minutes, not started), and whether Goldwater, Jurafsky and Manning (2010) report the more-frequent-neighbour effect.
