# Phonetic Lab 3.1

## Site structure and use

- `index.html` at the repository root opens the compact research story in `results/visualizations/showcase/index.html`.
- `lab.html` is Methods & Evidence: a visual account of the research pipeline, evaluation design, feature sets, measurement and detailed evidence for all four questions. Contextual story links jump to the relevant evidence section.
- `sentence-lab.html` retains the full original Q1 analytical dashboard, including its controls and saved results; the shared palette and type hierarchy now match the story.

From the repository root:

```sh
python3 scripts/validate_showcase.py
node --check results/visualizations/showcase/narrative.js
python3 -m http.server 8000
```

Open http://localhost:8000/. No fitting, npm or external data service is required. The existing bundled Plotly is used. Optional Geist and Newsreader fonts have local fallbacks. The story and methods pages share a compact stylesheet and chart renderer; the legacy dashboard retains its own functional styles and script.

## Data provenance and interpretation

The pipeline and five-fold speaker-grouped validation illustration describe the existing experiment; the fold diagram is schematic, not actual fold membership. Development and independent test counts are read from saved dataset tables. The feature inventory (7 lexical, 1 dictionary-coverage, 68 phonetic features) describes the existing Q1 specification. No model is trained or tuned in the browser.

- Word difficulty: `words/error_by_frequency.csv` and `error_by_density_within_frequency.csv` support linked selection across five Zipf strata. Raw conditional rates are not adjusted effects; OOV is separate. `logit_odds_ratios.csv` supplies the adjusted forest plot. Saved substitution examples use dictionary pronunciations, not actual acoustic measurements.
- Prediction: `summary_clip_prediction.csv` supplies absolute MAEs and marginal intervals; original independent comparison files supply paired Q1 and Q3 intervals. Reference-free and reference-based feature paths are distinct. Published review precision comes from `estimation/test_practical.csv` at a fixed 10% budget. The inline budget explorer ranks saved rounded predictions against a fixed actual worst decile (stable sort, ties preserve input order, ceil budget); random expectation uses observed target prevalence, not simulation. No new intervals are computed. Published 10% precision remains authoritative even if rounding changes tie order.
- Model sizes: `cross_model/error_summary.csv`, `paired_reduction.csv`, `agreement.csv`, `error_overlap.csv`, `error_by_frequency_by_model.csv`, `logit_odds_ratios_by_model.csv`, and `top20_wrong_for_all_three.csv` supply the comparison. Corpus WER includes insertions; reference-word errors count substitutions and deletions only. Conditional word errors concern aligned occurrences, not clip overlap or identical replacements. Similar odds ratios do not establish equivalence.
- Evidence: development model comparisons, generalization, consonant confusion, word rankings, paired effects, calibration, speaker/clip diagnostics and model transfer remain accessible. Clip diagnostic plots bin all observations on log(1+WER) axes; speaker means are individual points. Calibration is descriptive. Transcript highlights are illustrative; official normalized WER and edit counts remain authoritative.

`build_clip_diagnostics.py` regenerates `clip_diagnostics.json` from existing Q3 gzip predictions and matched transcripts. The ninth field is confidence-only prediction. `validate_narrative.py` verifies 29 required tables, cross-model frequency counts/rates and overlap lifts, plus generated diagnostics and examples against committed inputs. The original Q1 validator remains in place. No experimental output is overwritten.

## Acceptance checklist

1. Verify root navigation, Methods & Evidence deep links and direct Sentence Lab access. Confirm all Sentence Lab controls, WER calculator, alignment, speaker selection and plot colors using the production checkout.
2. Read the homepage without interacting: the primary results, denominators and qualifications should be visible. Check for clipped labels, overlapping annotations, or excess blank gaps.
3. Select all frequency strata; verify raw conditional detail, OOV and adjusted effects. Step through actual word examples.
4. Select prediction configurations and each review method; change the budget and verify the published 10% result remains fixed. Inspect paired intervals, clip/speaker diagnostics and calibration in Methods & Evidence.
5. Select each model pair and compare conditional word risk, clip agreement, frequency curves, and transcript examples. Inspect the cross-model diagnostic views in Methods & Evidence.
6. Verify the pipeline, split illustration, feature composition, and all four evidence sections. Check keyboard focus and narrow/mobile layout, including contained scroll for the detailed confusion map.
7. Inspect the browser console; run `python3 scripts/check_showcase_delivery.py` while serving locally and after deployment using the deployed URL. Validate the complete repository before merging.

Development QA used real Chromium/Plotly with a local test fixture, desktop and mobile screenshots, and interactive-control checks. Complete production-data browser testing, real external-font rendering and full preserved Sentence Lab visual verification remain local acceptance tasks.
