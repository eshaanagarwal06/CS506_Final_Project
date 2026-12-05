# Decision log (append-only)

Each entry: id, parent, kind, status, why, who, branch, evidence. Rejected options are recorded with the choice.

## D1. Reframe the study into four linked questions
- Parent: none. Kind: scope. Status: adopted.
- Why: the sentence-level question alone ends in a null ("sounds add nothing beyond length and rare words") with nothing to explain it. Prior work (Goldwater, Jurafsky and Manning 2010) finds recognizer errors are explained word by word: frequency, length, confusable neighbours. Sentence-level phoneme shares average that away. Reference-free WER estimation (Ali and Renals' e-WER line) gives the practical angle. Cross-model comparison was the proposal's stretch goal.
- Questions: sentences (Q1), words (Q2), reference-free estimation (Q3), cross-model (Q4). See GOAL.md.
- Rejected: (a) keep only Q1, too thin; (b) acoustic features from audio, too much new work for four days; (c) switch dataset, loses the existing 148,688-clip transcription.
- Who: Sushmit. Branch: study/integrated.

## D2. Build on the team's final-project branch
- Parent: D1. Kind: codebase. Status: adopted.
- Why: final-project (Eshaan, PR #10) is the team's rigorous, leakage-safe pipeline and the likely merge target. main's scripts are retired there.
- Rejected: building on main (would fork the team's direction).
- Branch: study/integrated from final-project at 0e166a6.

## D3. Fix the Windows crash and remove the NLTK data dependency
- Parent: D2. Kind: bug fix. Status: adopted, merged.
- Why: preprocess_data fsynced a read-only handle, which Windows rejects, so every preprocessing run failed on the only GPU machine. NLTK refuses data downloads through this network's proxy (SSRF guard); we did not override that guard.
- Fix: writable handle for fsync; call g2p-en's predict() directly for out-of-dictionary words.
- Evidence: predict-only output identical to the full G2p() pipeline on all 27,676 OOV words in train-other-500; reprocessed train-other-500 identical row for row to the legacy processed file; 66/66 tests pass on Windows.
- Rejected: setting NLTK_ALLOW_PROXIED_URLOPEN (weakens a security check); vendoring NLTK data.
- Branch: fix/windows-and-collection (merged into study/integrated).

## D4. Training data: keep the legacy transcripts; transcribe test-other fresh in FP32
- Parent: D2. Kind: data. Status: adopted.
- Why: re-transcribing all of train-other-500 takes about 15 GPU hours (measured 0.35 s/clip) and the trial run says the scientific answer will not change. The legacy transcripts were made with OpenAI Whisper base.en, FP32, default decoding. Transcribing test-other with the same model in FP32 and the same decoding keeps train and test comparable.
- Disclosed differences: the new collector seeds the temperature-fallback sampler per clip and records more metadata; legacy data has no collection manifest, so the strict two-split audit (make final) cannot pass and the model stages are run directly.
- Rejected: (a) full FP16 recollection (15 h, risk to the deadline); (b) FP16 test-other with FP32 train (avoidable precision mismatch).

## D5. Report the median baseline as the honest bar
- Parent: D1. Kind: method. Status: adopted (already in final-project's design).
- Why: MAE is minimised by the median, not the mean. On the November split the mean baseline scored 0.0665 and the median 0.0632, so the "11.6% better than baseline" claim shrinks to about 7%.
- Evidence: notes from the analysis session; experiments.py fits both constants.

## D6. Cross-model transcription of test-other with tiny.en, base.en, small.en (FP32)
- Parent: D1. Kind: data. Status: running.
- Why: answers Q4 cheaply (2,939 clips per model) and supplies the independent test set for Q1 and Q3.
- Rejected: cross-model on train-other-500 (hours per model, not needed for the question).

## D7. Shipped data and result files
- Parent: D4. Kind: reproducibility. Status: adopted.
- Why: graders must be able to rebuild every number without a GPU. data/release holds all transcripts (the 66 MB training CSV reuses main's git blob, so it adds no repository size). `.gitattributes` keeps release CSVs byte-exact, because collection manifests store their SHA-256 and git's line-ending conversion would break verification on other operating systems. Dashboards, SVG duplicates and large per-speaker tables are ignored and rebuilt by `make reproduce`; compact CSVs and PNGs are committed.
- Rejected: committing dashboards (12 MB of mostly embedded Plotly); Git LFS (extra setup for graders).

## D8. Q1 outcome (frozen, scored once)
- Parent: D1. Kind: result. Status: recorded.
- CV (148,688 clips, 210 fits): median baseline MAE 0.0608; gradient boosting text 0.0578, text+coverage 0.0552, +phonetics 0.0552 (delta 0.00002, 95% CI -0.00011 to 0.00015). Random forest and ridge show +0.6 to +0.75% from phonetics (intervals exclude 0); MLP +0.2% (includes 0).
- Independent test-other (2,939 clips, 33 speakers): primary comparison delta MAE 0.00006, 95% CI -0.00165 to 0.00191, sign-flip p = 0.95. Text beats the median by 10.0%, coverage adds 3.8%.
- Note: test-other is harder than train-other-500 (mean clip WER 13.4% vs 7.5%), so on the test set the mean constant beats the median constant.
- Evidence: results/experiments/study_v1/, results/visualizations/study_v1/.

## D9. Q2 outcome, and the word-identity check
- Parent: D1. Kind: result. Status: recorded.
- Result: frequency dominates (2.7% error for Zipf 6+ words, 35.6% below Zipf 3). With frequency, length, dictionary status, function-word status and position controlled, more-frequent neighbours (OR 1.13 per SD), having a homophone (1.29) and pronunciation variants (1.18) raise error odds; plain neighbour count does not (1.02, CI includes 1). Consonant swaps keep manner (42% vs 23% chance) and place (43% vs 29%); 25% differ only in voicing (6% chance). 9% of substitutions are same-sound.
- Check added: with speaker-grouped folds, sound identity (S) appeared to add 1.1% log-loss beyond confusability (C). Word-type-grouped folds (unseen words) cut that to 0.2% with an interval including 0, while C kept 1.3% (interval excludes 0). Reading: the S gain was per-word memorisation, so the report states sound identity adds nothing detectable.
- Rejected: reporting the speaker-grouped S gain as a phonetic effect (confounded by word identity); neighbour search over all pronunciations (noisier for names; first pronunciation kept, variants counted separately).
- Who: Sushmit. src/word_errors.py was built on its own branch; totals, frequency bands and neighbour counts were verified by brute force (one off-by-one explained by the lexicon excluding the key "nights'"). Branch: analysis/word-errors (merged).
- Evidence: results/words/SUMMARY.md, results/figures/words_*.

## D10. Q3 outcome
- Parent: D1. Kind: result. Status: recorded.
- Result on test-other (HGB, MAE): median 0.121, reference-text features 0.104, confidence and length only 0.094, Whisper output plus confidence and length 0.091, both together 0.079. Reference-free beats reference-text by 0.013 (95% CI 0.007 to 0.020, sign-flip p = 0.0002). Triage: top 10% predicted catches 50% true worst 10% (reference text 37%, random 10%). Speaker-level correlation 0.92. Models underpredict test-other's mean (10.9% vs 13.4%).
- Choices: hypothesis features read only predicted_text, avg_logprob and audio_seconds (checked by reading the code); the reference-text configuration reuses Q1's text_coverage set and reproduces Q1's test MAE exactly (0.10436), which confirms the same clips and fitting.
- Rejected: word-level confidence (not stored by the collector; would need re-transcription); processing time as a feature (machine-dependent).
- Who: Sushmit. src/estimate_wer.py was built on its own branch; the feature allowlist was checked, tests rerun, and the shared configuration cross-checked against Q1. Branch: analysis/estimate-wer (merged).
- Evidence: results/estimation/, results/figures/estimate_*.

## D11. Q4 outcome
- Parent: D6. Kind: result. Status: recorded. D6 transcription finished.
- Result: corpus WER tiny.en 14.5%, base.en 10.7%, small.en 7.3% on the same clips. base.en has 26% fewer errors than tiny.en (33 of 33 speakers improve), small.en 32% fewer than base.en (32 of 33). Clip Spearman 0.62 to 0.74, speaker Spearman 0.89 to 0.93, worst-10% overlap 49% to 62% (chance 10%). Word logit effects nearly identical across sizes. The Q3 estimator transfers (beats the constant on tiny.en and small.en); the reference-text predictor does not beat the constant on small.en.
- Rejected: medium.en (much slower to transcribe; a fourth point on the same curve was not needed to answer the question).
- Who: Sushmit (src/cross_model.py, src/word_cross_model.py). Evidence: results/cross_model/, results/figures/cross_model_*, results/figures/words_cross_model_*.

## D12. Report layout
- Parent: D1. Kind: presentation. Status: adopted.
- Why: graders read the README first. It now leads with the four answers and one summary figure (src/report_figures.py: all clip predictors on the same test clips, speaker-bootstrap intervals), then data, methods, results per question, limitations and reproduction. Eshaan's runbook moved to docs/RUNBOOK.md unchanged; the November report to docs/NOVEMBER_CHECKIN.md.
- Rejected: keeping the runbook at the top of the README (the CS506 report needs results first); a separate PDF report (duplicates the README).

## D13. Match the confidence definition between training and test (review round 1, M1)
- Parent: D4, D10. Kind: data fix. Status: adopted.
- Problem: the legacy training transcripts store avg_logprob as the duration-weighted mean of Whisper's segments (October tool transcribe_selection.py, 01fbd7d; all 3,000 clips shared with the October confidence study match it to the last digit). The new collector took a plain mean over segments, so Q3 trained on one definition and tested on another.
- Fix: collect_data.average_logprob now uses the legacy definition (unit-tested) and the manifest records it. test-other was re-transcribed with all three models (about 35 GPU minutes). Transcripts, WER and all error counts came out identical; avg_logprob changed only for clips with several segments (3.3% tiny.en, 2.6% base.en, 1.6% small.en). Q1, Q2 and the Q4 error comparisons do not use avg_logprob and are unchanged. The frozen Q1 run (study_v1) records the SHA-256 of the earlier test-other file; its transcripts and WER are identical to the new one.
- Effect on Q3: every test MAE moved by at most 0.0001; triage 50.0% to 50.3%. Conclusions unchanged. Added the comparison reference_text vs confidence_only (added after the round-1 reviewer computed it on the test set, so it is not a pre-planned test): 0.0098 (95% CI 0.0032 to 0.0171, p = 0.006).
- Also corrected: README said the new collector "fixes" the sampler seed; both runs seed per clip, with different formulas (legacy 506 + SHA-256 of the id; new SHA-256 of "42:id"). That matters only on clips where Whisper falls back to sampling.
- Rejected: matching the legacy seed formula too (would change transcripts on fallback clips and force re-scoring the frozen Q1 test for no expected gain); disclosing without re-transcribing (the GPU fix took 35 minutes).
- Who: found in review round 1; verified and fixed by Sushmit. Branch: fix/confidence-weighting. Evidence: data/release/*.metadata.json (confidence field), results/estimation/.

## D14. Q2 claims narrowed after review round 2 (N1, N2)
- Parent: D9. Kind: result revision. Status: adopted. Supersedes D9's reading that sound identity adds nothing while confusability does.
- N1: only sound identity on top of confusability had been tested. Added the reverse (L+S -> L+C+S) and reran the full word study (33 minutes). On unseen words (word-type folds, boosting): confusability alone +1.3% log-loss, sound identity alone +1.2% (both intervals exclude 0); each adds nothing detectable beyond the other (+0.3% and +0.2%, intervals include 0). Reading: sound-based information helps a little; the two descriptions are interchangeable and the data cannot pick one.
- N2: logit intervals were clustered by speaker only, although word properties repeat across every token of a word. Now two-way (speaker and word type). Still clear: more-frequent neighbours OR 1.13 (1.05 to 1.23), pronunciation variants 1.18 (1.08 to 1.28). No longer established: having a homophone (combined one-homophone effect 1.22, 1.00 to 1.50) and stop-word status (1.17, 0.98 to 1.40). Q4 per-model logits refitted the same way; frequency and more-frequent neighbours hold for all three sizes.
- Minor (N3, N4 and nitpicks): stable SVG ids; Q3 ridge caveat in README; speaker-overlap check in cross_model.transfer; provenance wording; several README numbers corrected.
- Rejected: keeping speaker-only intervals (understate uncertainty for per-word properties); a word-type-by-speaker bootstrap for the CV deltas (disclosed as a limitation instead; time).
- Process: on the user's instruction there is no third review round; these fixes were checked by tests and by rerunning, not by a new reviewer.

## D15. Reproduction check
- Parent: D7. Kind: verification. Status: passed.
- `make reproduce` ran end to end in a clean checkout of 73d00e6 (1 h 50 min, 8 threads). Q1 CV and test results identical to study_v1; word model comparisons, Q3 predictions and Q4 tables identical (float noise at the 1e-12 level only). Differences: run times, and the hand-written section of the Q3 summary, which has since been removed from the committed file.

## D16. Report figures restyled for general readers
- Parent: D12. Kind: presentation. Status: adopted.
- Why: the seven README figures were accurate but written for statisticians (MAE, Zipf, log(1 + neighbours), Spearman, log axes, 0 to 1 shares) and looked machine-made: centred slogan titles, a different bright colour per bar, legend boxes, capped error bars, bracketed notes on every bar.
- Change: one shared style (src/chart_style.py) taken from newsroom and statistics-office practice (Datawrapper's guidance on text in charts, the ONS chart specification): left-aligned plain-English title stating the finding, a grey line saying exactly what is measured, labels next to the data instead of legends, light gridlines in one direction, no ticks or boxes, grey for context and one strong colour, and a source line that keeps the technical detail. Blue means "needs the correct transcript" and red "uses only Whisper's output" wherever that split appears. Axes now read in real units (percentages, "1 in 10,000 words", "x1.5 the odds", error rates on the stretched agreement axes), the odds-ratio chart groups traits and greys out effects whose interval includes 1, and the consonant chart compares Whisper with random swaps row by row with examples. No numbers or intervals were dropped. The result tables are unchanged; only drawing code changed.
- New: src/redraw_figures.py and `make figures` redraw all seven from committed tables in seconds.
- Rejected: keeping log y-axes on the frequency chart (hard for general readers; the endpoints are labelled instead); copying a publication's branding.
- Who: Sushmit. Branch: figures/approachable. Evidence: results/figures/*.png.
