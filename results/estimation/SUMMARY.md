# Reference-free WER estimation (question 3)

Can a clip's WER be estimated without its reference transcript, using only Whisper's own output, its confidence (avg_logprob) and the clip length? Compared with features from the reference text. Positive delta = second configuration is better (lower MAE).

Command: `python src/estimate_wer.py --train-raw data/release/train-other-500_base.en_results.csv --train-processed data/processed/legacy/train-other-500_base.en_processed.csv.gz --test-raw data/release/test-other_base.en_results.csv data/release/test-other_tiny.en_results.csv data/release/test-other_small.en_results.csv --output-dir results/estimation --figure-dir results/figures`
Run time: 2.2 minutes.
Training data: 148,688 clips, 1166 speakers, five speaker-grouped folds (seed 42).

## Cross-validation (primary model: histogram gradient boosting)

| config | mae | mae_ci_low | mae_ci_high | rmse | r2 | pearson | spearman | speaker_macro_mae |
|---|---|---|---|---|---|---|---|---|
| median_constant | 0.061 | 0.059 | 0.063 | 0.139 | -0.035 | -0.019 | -0.020 | 0.060 |
| mean_constant | 0.065 | 0.063 | 0.066 | 0.137 | -0.000 | -0.023 | -0.018 | 0.064 |
| reference_text | 0.055 | 0.054 | 0.057 | 0.125 | 0.165 | 0.407 | 0.389 | 0.054 |
| confidence_only | 0.052 | 0.051 | 0.053 | 0.123 | 0.199 | 0.447 | 0.469 | 0.051 |
| hypothesis_text | 0.056 | 0.054 | 0.058 | 0.128 | 0.129 | 0.365 | 0.387 | 0.055 |
| hypothesis_all | 0.049 | 0.048 | 0.051 | 0.118 | 0.261 | 0.512 | 0.540 | 0.048 |
| upper_bound | 0.044 | 0.043 | 0.046 | 0.109 | 0.368 | 0.607 | 0.621 | 0.044 |

Findings (cross-validation):

- Features from Whisper's output reach MAE 0.049 against 0.061 for the median guess and 0.055 for reference-text features. Pearson correlation with true clip WER is 0.51.
- Confidence and duration alone give MAE 0.052; adding the text features of the output gives 0.049. Adding reference features on top gives 0.044.

Paired comparisons (speaker-cluster bootstrap, 95% interval on delta MAE):

| first | second | control_mae | extended_mae | delta_mae | delta_ci_low | delta_ci_high | relative_mae_improvement | p_value |
|---|---|---|---|---|---|---|---|---|
| median_constant | hypothesis_all | 0.061 | 0.049 | 0.012 | 0.011 | 0.012 | 0.191 | None |
| reference_text | hypothesis_all | 0.055 | 0.049 | 0.006 | 0.005 | 0.007 | 0.109 | None |
| reference_text | confidence_only | 0.055 | 0.052 | 0.003 | 0.003 | 0.004 | 0.058 | None |
| confidence_only | hypothesis_all | 0.052 | 0.049 | 0.003 | 0.003 | 0.003 | 0.054 | None |
| hypothesis_all | upper_bound | 0.049 | 0.044 | 0.005 | 0.004 | 0.005 | 0.097 | None |

## Independent test (test-other, base.en, 2,939 clips, 33 speakers)

Models fitted once on all training clips; the choice (HGB hypothesis_all) was fixed in advance. The test file was transcribed with the newer collector. Model, precision, decoding and the duration-weighted avg_logprob definition match the legacy training run; the per-clip seed formula differs, which matters only for clips where Whisper falls back to sampling.

| config | mae | mae_ci_low | mae_ci_high | rmse | r2 | pearson | spearman | speaker_macro_mae |
|---|---|---|---|---|---|---|---|---|
| median_constant | 0.121 | 0.102 | 0.142 | 0.206 | -0.207 | n/a | n/a | 0.118 |
| mean_constant | 0.118 | 0.102 | 0.137 | 0.196 | -0.100 | n/a | n/a | 0.115 |
| reference_text | 0.104 | 0.091 | 0.120 | 0.165 | 0.218 | 0.485 | 0.366 | 0.101 |
| confidence_only | 0.095 | 0.085 | 0.105 | 0.154 | 0.321 | 0.580 | 0.538 | 0.092 |
| hypothesis_text | 0.112 | 0.099 | 0.127 | 0.182 | 0.054 | 0.310 | 0.257 | 0.109 |
| hypothesis_all | 0.091 | 0.082 | 0.102 | 0.150 | 0.360 | 0.615 | 0.573 | 0.089 |
| upper_bound | 0.079 | 0.071 | 0.089 | 0.123 | 0.568 | 0.759 | 0.663 | 0.077 |

Paired comparisons (sign-flip p-value, 10,000 permutations):

| first | second | control_mae | extended_mae | delta_mae | delta_ci_low | delta_ci_high | relative_mae_improvement | p_value |
|---|---|---|---|---|---|---|---|---|
| median_constant | hypothesis_all | 0.121 | 0.091 | 0.029 | 0.020 | 0.040 | 0.241 | 0.0001 |
| reference_text | hypothesis_all | 0.104 | 0.091 | 0.013 | 0.007 | 0.020 | 0.124 | 0.0002 |
| reference_text | confidence_only | 0.104 | 0.095 | 0.010 | 0.003 | 0.017 | 0.094 | 0.0058 |
| confidence_only | hypothesis_all | 0.095 | 0.091 | 0.003 | 0.002 | 0.005 | 0.033 | 0.0007 |
| hypothesis_all | upper_bound | 0.091 | 0.079 | 0.012 | 0.009 | 0.015 | 0.131 | 0.0001 |

Practical views (HGB):

| config | speaker_mean_pearson | speaker_mean_spearman | triage_precision_top10 | triage_ci_low | triage_ci_high | mean_predicted_wer | mean_actual_wer |
|---|---|---|---|---|---|---|---|
| reference_text | 0.390 | 0.539 | 0.371 | 0.329 | 0.453 | 0.113 | 0.134 |
| confidence_only | 0.928 | 0.897 | 0.500 | 0.439 | 0.554 | 0.111 | 0.134 |
| hypothesis_text | 0.476 | 0.532 | 0.286 | 0.252 | 0.347 | 0.104 | 0.134 |
| hypothesis_all | 0.915 | 0.895 | 0.503 | 0.446 | 0.559 | 0.109 | 0.134 |
| upper_bound | 0.882 | 0.836 | 0.595 | 0.545 | 0.655 | 0.118 | 0.134 |

- Test MAE 0.091 against 0.121 for the median guess; clip-level Pearson 0.62.

## Transfer to other Whisper sizes (exploratory)

The base.en-trained hypothesis_all model applied unchanged to other models' test-other transcripts. Not a planned comparison; interpret with care.

| model_size | n_clips | mae | median_baseline_mae | pearson | mean_actual_wer |
|---|---|---|---|---|---|
| base.en | 2939 | 0.091 | 0.121 | 0.615 | 0.134 |
| tiny.en | 2939 | 0.110 | 0.159 | 0.659 | 0.180 |
| small.en | 2939 | 0.076 | 0.090 | 0.558 | 0.091 |

## Permutation importance

Computed on test-other. See permutation_importance.csv.

## Limitations

- Audio is read LibriSpeech; results may not carry to noisy or spontaneous speech.
- Hypothesis features use Whisper base.en output; avg_logprob from other models is not calibrated alike.
- Training transcripts come from an older collection run than test-other (see above).
- Intervals resample speakers, so they reflect speaker variation, not model-fitting randomness.
