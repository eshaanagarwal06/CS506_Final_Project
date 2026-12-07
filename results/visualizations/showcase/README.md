# Phonetic Lab — Release 1.0

A static, self-contained presentation layer for the existing CS506 study_v1 exports. Plotly.js 3.3.1 is bundled locally (MIT); no ManimGL, npm, CDN, backend, new model fitting or data copy is required. System fonts are used so the site is not dependent on remote font downloads.

## Install and preview

Start from the up-to-date repository branch containing `results/visualizations/study_v1/development` and `evaluation`. Copy the ZIP's `results/visualizations/showcase/` and `scripts/validate_showcase.py` to the corresponding paths at the repository root. Do not delete study_v1 CSV files: the website still reads them. The old HTML dashboards may be retired separately.

```sh
python3 scripts/validate_showcase.py
python3 -m http.server 8000
```

Open `http://localhost:8000/results/visualizations/showcase/index.html`. Serve over HTTP rather than opening the HTML via file://, because CSVs are fetched by the browser. Stop the server with Ctrl+C.

## Manual acceptance checklist

1. The hero reports 148,688 development clips / 1,166 speakers and 2,939 independent clips / 33 speakers (for the verified study_v1 snapshot).
2. Scroll through the story; the explanatory panel changes, and illustrative examples are explicitly labeled.
3. In Dataset Explorer toggle development/evaluation; check counts and click a WER range to see its share.
4. In Phonetic Atlas select a phoneme, search for a bigram, click a matrix cell; check correlation, availability and summary points against CSV.
5. In Model Laboratory toggle MAE, RMSE, R² and macro MAE, select multiple models and trained configurations, click a bar, and toggle improvement relative to the control. Fold scores stay absolute. Missing configurations are not estimated.
6. Switch feature additions/removals and click an interval point; verify its saved comparison. No arbitrary combinations are trained.
7. In Error Inspector lasso or box-select speakers using the Plotly toolbar; check selected count, mean speaker delta, clip-weighted delta and optional linked case list. Click a point and reset; change minimum clips; download selected CSV. Change stage and check reset behavior. Sentence-length chart is stage-wide and intentionally not linked to the speaker filter.
8. In the Dataset Explorer, expand the optional WER calculator (default 60%, extreme preset 3300%), then in Error Analysis select curated cases. Expect five development and three independent cases with no speaker filters. Verify unique audio IDs, fixed-order configuration comparisons, missing predictions labeled Not saved, the four-color illustrative alignment, and case interpretations. Enable the optional linked case filter, filter speakers, then clear the case filter. Confirm all metrics against failure_cases.csv; the display alignment is not official WER alignment.
9. In Findings check control MAE ≈0.104365, full MAE ≈0.104305, ΔMAE ≈0.00005944, relative reduction ≈0.057%, p≈0.9519, and interval crossing zero. Speaker selection must not alter these fixed results.
10. Resize to phone width, test keyboard navigation, hover/click the graphs, and check DevTools Console for errors. Check that no links to the retired visualization pages appear; CSV download links remain available.

## Limitations and provenance

The new site reads 14 development and 8 evaluation CSV tables directly from study_v1. It intentionally avoids several large/possibly uncommitted exports, so it does not provide arbitrary clip-level drilldown, raw audio, or full density/residual-bin linking. The original failure examples are deterministic and may repeat. The curated view selects five development and three evaluation IDs by observable behavior, consolidates repeated rows per clip/configuration, and retains a link to the full saved CSV. These handpicked examples cannot establish population prevalence. The current transcript diff does not reproduce the official word-level alignment or imply a phonetic causal mechanism. Feature summaries use saved quantiles, not invented histograms. Development is the only stage for model comparisons/feature selection; independent subgroup analysis is descriptive and the prespecified independent result is fixed. No dataset, training script, model, or previous plot is modified.

The current public-repository CSV headers and selected values were inspected through GitHub. The older uploaded ZIP snapshots did not contain study_v1. JS syntax and the Python validator were tested locally with small synthetic fixtures; full production validation was previously confirmed by the user; browser rendering of this release still requires local review. No fixture data are distributed in this ZIP.

## Error laboratory update

The curated IDs and qualitative interpretations are stored in `CURATED_CASES` in `dashboard.js`. The calculator uses synthetic edit counts; the transcript display uses a minimum edit-distance alignment with simplified display-token normalization, not the original WER scoring pipeline. No absent prediction is estimated. The smooth-scrolling story patch is included in these replacement files.

Speaker filters partition the eligible cohort at ±0.0005 MAE (±0.05 percentage points). Near zero is a descriptive visualization threshold, not a significance or equivalence test. With minimum clips set to zero, expected counts (all / improved / worsened / near zero) are development 1166 / 384 / 333 / 449 and evaluation 33 / 13 / 12 / 8 for the inspected production snapshot. Check empty-state messaging and reset.

## Editorial layout update

Section 5 uses a difference scatterplot: x = control MAE × 100 (% WER units), y = (control MAE − full MAE) × 100 (percentage points). A positive value favors full features. All speakers remain within the full-cohort axis limits for the selected stage; the shaded band is ±0.05 pp. Selection and download preserve original saved ratio values in the CSV. Sentence-length plots remain stage-wide. The speaker table and the WER calculator are collapsed by default (calculator is now in section 02). Curated cases are not filtered by speaker selection unless the visitor explicitly enables the link. The two-column panels stretch to matching heights on desktop and stack on small screens. Main sections are 01–06 with local subsections numbered hierarchically.

Testing: check the delta chart axis labels, threshold band and selection, then check matching card heights and compact case tabs on desktop and mobile. No saved experimental results are changed. Syntax, HTML IDs and simulated-DOM interaction tests passed; browser rendering still requires local review.

## Release 1.0 verification
The homepage shows Phonetic Lab 1.0 after all required CSVs load. CSS and JS use versioned query parameters. Use scripts/check_showcase_delivery.py while serving the repository on port 8000 to check the local files and the bytes served by HTTP. This check does not exercise browser rendering.
