# Phonetic Lab 3.0

One GitHub Pages entry point (`index.html` at the repository root) opens the research story at `results/visualizations/showcase/index.html`. The full original sentence-level dashboard is `sentence-lab.html`; `lab.html` contains additional saved evidence. The previous releases remain available through Git history and their branches, not separate deployments.

## Run

From the repository root:

```sh
python3 scripts/validate_showcase.py
node --check results/visualizations/showcase/narrative.js
python3 -m http.server 8000
```

Open http://localhost:8000/. No model fitting, npm or external data service is required. The existing bundled Plotly is used. Optional Geist/Newsreader fonts load from Google Fonts, with system/Georgia fallback. The charts do not depend on the fonts being available.

## Story and data provenance

- Word difficulty: `words/error_by_frequency.csv` and `error_by_density_within_frequency.csv` are linked by the five supported Zipf strata. Raw conditional rates are not adjusted effects. OOV is separate. `logit_odds_ratios.csv` supplies the permanent adjusted forest plot. Word and consonant examples come from the saved substitution tables; dictionary pronunciation is not a measurement of actual acoustics.
- Prediction: `summary_clip_prediction.csv` supplies the absolute MAEs and marginal intervals; the paired Q1 and Q3 intervals come from the original independent comparison files. Reference-free and reference-based pathways are not one cumulative sequence. Human-review precision is read from `estimation/test_practical.csv` at the fixed 10% budget. The square grid is an explicitly illustrative representation of precision. A separate exploratory budget control ranks the saved rounded predictions against a fixed actual worst decile (stable sort, ties preserve input order, ceil budget). The random expectation uses the observed target prevalence; it is not a random simulation. No new confidence intervals are computed. The published 10% numbers are authoritative even if rounded predictions change tie ordering.
- Model sizes: `cross_model/error_summary.csv`, `paired_reduction.csv`, `agreement.csv`, `error_overlap.csv`, `error_by_frequency_by_model.csv`, `logit_odds_ratios_by_model.csv`, and `top20_wrong_for_all_three.csv` supply the linked comparison. Corpus WER includes insertions; reference-word errors do not. Conditional word errors use aligned reference-word occurrences, not clip-level overlap or identical replacements. Similar odds ratios do not establish formal equivalence.
- Supporting views preserve the original 2.1 evidence. Individual-clip diagnostic plots bin every observation on log(1+WER) axes; speaker means remain individual points. Calibration is descriptive. Transcript highlighting is illustrative, and official normalized WER/edit counts remain authoritative. No research output is overwritten.

`build_clip_diagnostics.py` regenerates `clip_diagnostics.json` from the existing Q3 gzip predictions and matched transcripts. A ninth field, confidence-only prediction, extends the 2.1 export for the budget explorer. `validate_narrative.py` verifies 29 required tables, cross-model frequency counts/rates and overlap lifts, and the exact generated diagnostics and examples against committed source files. The original Q1 validator remains in place.

## Acceptance checklist

- Root, Sentence Lab and Research Lab navigation work; full Sentence Lab controls, WER calculator, case alignment and speaker selection remain available.
- Read the story without clicking anything: the three primary comparisons and their qualifications are visible.
- Click the frequency points/markers and accessible band selectors; inspect all five conditional distributions. Verify the separate OOV note.
- Open the model-family, generalization, confusion map and word ranking details. Inspect cells and examples.
- Click prediction points and use its keyboard select; verify the paired intervals. Select all four review methods; adjust budget, keeping the published 10% figures fixed. Inspect clip density, speaker and calibration views.
- Click two model markers or a pair selector; both word/clip overlap and word-frequency/odds plots update. Open persistence details before and after a pair change; compare transcript examples across sizes.
- Check browser console, keyboard focus, 390px mobile and 1280px desktop; ensure no clipped labels, overflow or empty plots. Run `python3 scripts/check_showcase_delivery.py` while serving locally, and with the deployed URL after merging to main.
