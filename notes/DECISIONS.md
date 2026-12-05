# Decision log (append-only)

Each entry: id, parent, kind, status, why, who, branch, evidence. Rejected options are recorded with the choice.

## D1. Reframe the study into four linked questions
- Parent: none. Kind: scope. Status: adopted.
- Why: the sentence-level question alone ends in a null ("sounds add nothing beyond length and rare words") with nothing to explain it. Prior work (Goldwater, Jurafsky and Manning 2010) finds recognizer errors are explained word by word: frequency, length, confusable neighbours. Sentence-level phoneme shares average that away. Reference-free WER estimation (Ali and Renals' e-WER line) gives the practical angle. Cross-model comparison was the proposal's stretch goal.
- Questions: sentences (Q1), words (Q2), reference-free estimation (Q3), cross-model (Q4). See GOAL.md.
- Rejected: (a) keep only Q1, too thin; (b) acoustic features from audio, too much new work for four days; (c) switch dataset, loses the existing 148,688-clip transcription.
- Who: Claude (lead), on the user's instruction to make the project coherent. Branch: study/integrated.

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
