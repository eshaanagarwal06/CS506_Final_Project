# Phonetic Lab 1.0 — Website documentation

<!-- phonetic-lab-docs -->

## Overview

Phonetic Lab is a static interactive showcase of the sentence-level experiments (Q1) in the CS506 final project. It explores dataset characteristics, phonetic features, model comparisons, prediction errors and the frozen independent evaluation.

**Live website:** [Phonetic Lab 1.0](https://eshaanagarwal06.github.io/CS506_Final_Project/)

## Running locally

From the repository root (on a branch containing the showcase and committed experiment tables):

```bash
python3 scripts/validate_showcase.py
python3 -m http.server 8000
```

Open [http://localhost:8000/](http://localhost:8000/). The root page redirects to the showcase. Stop the server using `Ctrl+C`. Serve the files over HTTP rather than opening HTML directly, because the browser fetches CSV files. If port 8000 is occupied, choose another port and adjust the URLs accordingly.

### Requirements

- Python 3 and a modern browser.
- The committed experimental CSV tables listed in the data dependencies below.

No virtual environment, extra packages, GPU, Node.js, ManimGL, training or external visualization service is needed to view the website. These instructions are separate from reproducing the experimental pipeline; see the [main README](../README.md) for that workflow.

## Architecture

The site uses HTML, CSS, vanilla JavaScript and locally bundled Plotly.js. Interactive filtering, chart rendering and descriptive summaries run in the browser; no backend or model fitting is involved.

| File | Purpose |
|---|---|
| [`index.html`](../index.html) | Root entry point; redirects to the showcase |
| [`showcase/index.html`](../results/visualizations/showcase/index.html) | Website structure |
| [`showcase/styles.css`](../results/visualizations/showcase/styles.css) | Responsive layout and styling |
| [`showcase/dashboard.js`](../results/visualizations/showcase/dashboard.js) | Chart rendering, interactions and descriptive calculations |
| [`showcase/vendor/`](../results/visualizations/showcase/vendor/) | Bundled Plotly.js and license |
| [`scripts/validate_showcase.py`](../scripts/validate_showcase.py) | Data and file consistency checks |
| [`scripts/check_showcase_delivery.py`](../scripts/check_showcase_delivery.py) | Release file and HTTP delivery verification |

## Data dependencies

The website loads 14 development and eight evaluation CSV tables directly from:

- `results/visualizations/study_v1/development/`
- `results/visualizations/study_v1/evaluation/`

Keep these tables available even if the original HTML dashboards are retired. The site does not modify experimental results or train models. The complete list of required tables is defined in `scripts/validate_showcase.py`.

## Interactive features

- Scroll-driven research story.
- Dataset distributions and optional WER calculator.
- Phonetic feature explorer and clickable correlation matrix.
- Model comparisons, fold scores and feature ablation intervals.
- Speaker-level differences, selection and sentence-length diagnostics.
- Curated transcript examples and saved model prediction comparisons.
- Fixed independent evaluation and statistical uncertainty.

## Methodological safeguards

Development uses speaker-grouped out-of-fold predictions; model selection is restricted to development. The prespecified independent test comparison remains fixed. Speaker selections and subgroup summaries are descriptive and do not establish statistical significance. The near-zero filter uses a descriptive tolerance of ±0.0005 MAE (±0.05 percentage points), not an equivalence test. The handpicked error cases illustrate distinct behaviors rather than prevalence; word highlighting is a simplified display alignment, not official WER scoring. Feature correlations are descriptive, not causal.

## Verification

Run `python3 scripts/validate_showcase.py` from the repository root. While the HTTP server is running, open another terminal at the repository root and run:

```bash
python3 scripts/check_showcase_delivery.py
```

For another port, supply the base URL, e.g. `python3 scripts/check_showcase_delivery.py http://localhost:8001`. This checks the release hashes of the HTML, CSS and JavaScript locally and over HTTP. It does not test browser rendering or interactions. If a future release changes these assets, update the expected hashes intentionally after review.

Use the [manual acceptance checklist](../results/visualizations/showcase/README.md#manual-acceptance-checklist) to verify the interactive features, browser console and responsive layout.

## Deployment

The intended GitHub Pages configuration is **Deploy from a branch → main → / (root)**. Merge reviewed changes into `main` and check that the Pages deployment succeeds. The root `index.html` redirects to `results/visualizations/showcase/`; keep the directory and its relative CSV paths intact. Verify the public root URL and a few interactions after deploying. No separate application server is required.

The README remains the repository's project documentation. The Pages homepage is the interactive showcase.
