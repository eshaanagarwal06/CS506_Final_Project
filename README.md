# Where does Whisper make mistakes, and can we predict them?

CS506 final project. We study the errors of OpenAI's Whisper speech recognizer on LibriSpeech audiobook recordings. The project began with one question: do the sounds in a sentence predict how badly Whisper transcribes it? Answering that properly led to three more, because the first answer was "no", and a bare "no" does not explain where the errors actually come from.

<!-- phonetic-lab-launch:start -->
## [▶ Launch Phonetic Lab 3.1 — Interactive Website](https://eshaanagarwal06.github.io/CS506_Final_Project/)

**Explore the research interactively.** Investigate speech errors, phonetic patterns, model comparisons, and the independent evaluation in our interactive research story across all four questions, with a separate Research Lab for technical exploration. No installation required.
<!-- phonetic-lab-launch:end -->

**Presentation video:** https://www.youtube.com/watch?v=s-3-R7xkn4c.

## How to build and run

You need Python 3.12 and GNU make. From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
make setup TORCH_SPEC=torch==2.10.0 TORCH_INDEX=https://download.pytorch.org/whl/cpu   # installs every dependency, then checks the environment
make test                        # 135 unit tests, about a minute
make figures                     # redraws the report figures from the committed results, seconds
make reproduce                   # rebuilds every reported result from data/release on CPU, about 1.5 hours
```

`make setup` installs PyTorch (the CPU build with the line above; leave out `TORCH_INDEX` for a GPU build) and the pinned packages in `requirements.txt`, then checks that each one imports and works. `make help` lists every target. On Windows, run the same commands from Git Bash with `mingw32-make` or any GNU make.

`make reproduce` writes most results over the committed files, so `git diff` afterwards shows any change in the numbers. Q1 is rebuilt into `results/experiments/repro/` for comparison with the committed `results/experiments/study_v1/`. A few files record run times or the command line, which differ on every run. Single questions can be rebuilt with `make reproduce-sentences`, `reproduce-words`, `reproduce-estimation`, `reproduce-cross-model` or `reproduce-summary`. Importing the g2p-en package may print NLTK download warnings when its data is missing; they are harmless, because the code does not use that data. Transcribing audio again needs a CUDA GPU and is described in [docs/RUNBOOK.md](docs/RUNBOOK.md).

**Supported environments.** Python 3.12 on Linux (Ubuntu, in the GitHub workflow) and on Windows 11 (Git Bash with GNU make). `make setup` also accepts a working Python 3.13 or 3.14 environment. macOS has not been tested. Everything reported here runs on a CPU; only re-transcribing audio needs an NVIDIA GPU with CUDA. FFmpeg is optional.

**Testing.** `make test` compiles the code and runs the unit tests. `make check` also verifies the installed environment, and `make smoke` runs the pipeline end to end on a small synthetic dataset. The GitHub workflow in `.github/workflows/ci.yml` runs `make setup`, `make check` and `make smoke` on every push and pull request.

![Summary of clip-level prediction](results/figures/summary_clip_prediction.png)

<!-- phonetic-lab-local:start -->
### Running the interactive website

[Phonetic Lab 3.1](https://eshaanagarwal06.github.io/CS506_Final_Project/) is available online without installation. To run the website locally, execute the following from the repository root:

```bash
python3 scripts/validate_showcase.py
python3 -m http.server 8000
```

Open [http://localhost:8000/](http://localhost:8000/) in your browser. Stop the server with `Ctrl+C`.

The website uses the committed experimental results, HTML, CSS, JavaScript and a locally bundled Plotly.js library. No additional Python packages, GPU, model training or external visualization services are required. See [Website documentation](docs/SHOWCASE.md) for setup, architecture, validation and deployment details.
<!-- phonetic-lab-local:end -->

## The four questions

1. Do phonetic features of the reference transcript predict a clip's word error rate (WER) beyond length, word rarity and dictionary coverage?
2. Which words does Whisper get wrong? Do sound-based properties matter once frequency and length are controlled, and which sounds get confused?
3. Can a clip's WER be estimated without the reference transcript, from Whisper's output and confidence alone?
4. Are the same clips and words hard for Whisper tiny.en, base.en and small.en?

WER is the number of word substitutions, deletions and insertions divided by the number of words in the correct transcript. A WER of 0.10 means roughly one word in ten is wrong.

## The short answer

**Sentences (Q1).** The sounds in a sentence do not help predict its error rate once you know its length, how rare its words are, and how many of its words are missing from a pronunciation dictionary. On an independent test set of 33 new speakers, adding 68 phonetic features changed the average prediction error by 0.006 percentage points, which is pure noise. Length, word rarity and dictionary coverage beat a constant guess by 13%.

**Words (Q2).** Errors happen word by word, and word frequency dominates: rare words are misrecognised 13 times as often as common ones. Sound adds a little on top of that. Words that sound like a more common word and words with several pronunciations are riskier. When our error-prediction model is tested on words it never saw in training, sound-based information still helps by about 1%, but these confusability measures and the plain list of sounds in a word carry the same information, so the data cannot say which of the two is the real cause. When Whisper swaps one consonant for another, the replacement shares the manner or place of articulation far more often than chance, and a quarter of swaps change only the voicing, as in "p" for "b".

**Prediction without the answer key (Q3).** Whisper's own confidence and the clip length predict a clip's error rate better than the features we computed from the correct transcript (length, word rarity, dictionary coverage and the sound features). Of the 10% of clips with the highest predicted error, about half are truly among the worst 10%, five times better than chance. New audio needs no correct transcript, only a labelled set to train on, so this can rank clips for human checking in practice.

**Model sizes (Q4).** Bigger Whisper models make fewer errors on the same clips (corpus WER on test-other: tiny.en 14.5%, base.en 10.7%, small.en 7.3%), but they struggle on the same clips and the same words. The effects of word frequency, more-common sound-alikes and pronunciation variants from Q2 have nearly the same size for all three models.

## Data

**Audio and correct transcripts.** LibriSpeech, read English audiobooks ([openslr.org/12](https://www.openslr.org/12/)), Hugging Face revision `71cacbf`. We use the "other" splits, which hold the speakers recognizers find harder.

**Training and development.** All 148,688 clips of `train-other-500` (1,166 speakers, about 497 hours), transcribed by Whisper `base.en`.

**Independent test.** All 2,939 clips of `test-other` (33 different speakers, 5.3 hours), transcribed by Whisper `tiny.en`, `base.en` and `small.en` with the same decoding settings and full (FP32) precision as the training transcripts. No test speaker appears in training. The test set is harder than training: the average clip WER for base.en is 13.4% on test against 7.5% in training.

**Scoring.** WER is computed after Whisper's English text normalizer, so "fifteen" and "15" or "Mr" and "Mister" count as the same word.

**Pronunciations.** Each word gets its first pronunciation in the CMU Pronouncing Dictionary, with stress marks removed. Words the dictionary lacks (mostly names) get a pronunciation guessed by the g2p-en neural model.

All transcripts ship in [`data/release/`](data/release/README.md), so every number below can be rebuilt on an ordinary computer without a GPU.

## Data Cleaning and Validation

Before calculating WER, we normalize both the reference and predicted transcripts using Whisper's English text normalizer. This prevents differences in capitalization, punctuation, number formatting and common abbreviations from being incorrectly counted as recognition errors.

We validate the collected data for missing identifiers, duplicate audio clips, invalid WER values and inconsistent word-error counts. Empty predictions are retained because a recognizer failing to produce a transcript is a valid outcome. WER values above 100% are also retained because insertions can cause the number of errors to exceed the number of reference words.

Reference words missing from CMUdict are processed using grapheme-to-phoneme conversion rather than discarded. Pronunciation sequences and raw-to-processed data consistency are validated before feature extraction.

For word-level analysis, non-alphabetic tokens, primarily numbers introduced by text normalization, are excluded. This removes 35,883 tokens (0.7%) from the training word-level analysis, leaving approximately 4.82 million word tokens.

Finally, we check for overlapping audio and speaker identifiers between training and independent test data. All learned feature statistics are computed using only the training portion of each cross-validation fold to prevent data leakage.

## Methods

**Q1, sentences.** Each clip gets 76 features computed from its correct transcript only, never from Whisper's output. They cover text length and word rarity (7 features), the share of words missing from the pronunciation dictionary ("coverage"), and 68 phonetic features: the share of each sound, the 20 most common sound pairs, sound diversity, consonant clusters and syllables per word. Word-rarity and sound-pair statistics are learned inside each training fold, so nothing leaks from validation speakers. Four model families (ridge regression, random forest, gradient boosting and a small neural network) are trained on nine feature sets with five-fold cross-validation grouped by speaker, and the best family also on four "leave one group out" sets. Grouping by speaker means a model is always scored on voices it never trained on.

The primary comparison was fixed before looking at the test set: text plus coverage against text plus coverage plus phonetics, within the model family that does best on both. That pair was fitted once on all training clips and scored once on test-other. The main score is the mean absolute error (MAE) of the predicted WER. The honest baseline is always guessing the training median, because the median is the constant with the lowest MAE. Intervals come from resampling whole speakers (the bootstrap), and the test comparison also uses a paired sign-flip test.

**Q2, words.** Each reference word is aligned with Whisper's output and marked correct, substituted or deleted. That gives 4.8 million words of 61,379 different types. Each word is described by its frequency in general English (from the wordfreq package, on the Zipf scale where 3 means once per million words and 6 means once per thousand), its length, whether the dictionary knows it, whether it is a stop word (a very common word such as "the" or "in", from scikit-learn's stop-word list), and its position. Three sound-based measures describe how confusable it is: how many dictionary words differ from it by one sound ("neighbours"), how many of those neighbours are more common than it, and whether it has a homophone. We also count its pronunciation variants.

A logistic regression with standard errors clustered by both speaker and word gives interpretable effects. Gradient boosting compares feature groups by how well they predict errors on held-out data (log-loss). That comparison is run twice: once holding out speakers, and once holding out whole word types, so the model cannot simply memorise each word's error rate. Finally, substituted word pairs are aligned sound by sound, and the consonant swaps are compared with what random swaps would produce.

**Q3, without the reference.** The same clip-level prediction as Q1, but using only what exists in deployment: Whisper's transcript (its length, word rarity, repetition and similar), its confidence, and the audio length. The confidence score (`avg_logprob`) is the average log-probability of Whisper's output tokens within each segment, averaged over segments weighted by their duration, defined the same way for training and test. These are compared with the reference-text features from Q1 on the same folds and the same test clips.

**Q4, model sizes.** Error rates, paired error reductions, clip-level and word-level agreement, and the Q2 logistic model, for tiny.en, base.en and small.en on the same 2,939 test clips. We also check whether predictors trained on base.en transfer to the other sizes.

## Results

### Q1: sounds add nothing beyond length, rarity and coverage

Gradient boosting was the best model family. In cross-validation on 148,688 clips it reached an MAE of 0.0552 with text and coverage, against 0.0608 for guessing the median. Adding the phonetic features changed that by 0.00002 (95% interval -0.00011 to 0.00015). On their own, the phonetic features did worse than the constant guess (0.0616). Weaker model families gained under 1% from them; the best one gained nothing.

The independent test confirmed this. The primary comparison changed MAE by 0.00006 (95% interval -0.0017 to 0.0019, sign-flip p = 0.95). Text features beat the median by 10.0%; adding coverage brought that to 13.4%. The figure at the top shows these bars. On this harder test set the training mean (MAE 0.118) is a slightly tougher constant than the median (0.121), so every "better than the median" percentage on the test set would be about two points lower against the mean. Their intervals are wide and overlap because every predictor finds the same speakers hard; the paired tests on identical clips are what separate them.

Full tables: [`results/experiments/study_v1/`](results/experiments/study_v1/). Interactive Q1 results: [Sentence Research Lab](https://eshaanagarwal06.github.io/CS506_Final_Project/results/visualizations/showcase/sentence-lab.html).

### Q2: errors follow word frequency first, and sound a little

![Word error rate by frequency](results/figures/words_error_vs_frequency.png)

On the training split, base.en misrecognises 5.5% of words (counting substitutions and deletions). The commonest words (Zipf 6 and above) are wrong 2.7% of the time and words rarer than one in a million 35.6% of the time. Words missing from the frequency list altogether, mostly names, are wrong 81% of the time.

![What raises the odds of a word error](results/figures/words_odds_ratios.png)

With frequency, length, dictionary status, stop-word status and position held fixed, two sound-based properties clearly raise the odds of an error:

- more sound-alike words that are more common than the word itself: 13% higher odds per standard deviation of log(1 + count) (interval 5% to 23%);
- more pronunciation variants: 18% higher odds per standard deviation (8% to 28%).

Having one homophone points the same way (about 22% higher odds) but its interval just reaches no effect (1.00 to 1.50), so it is not established. The intervals allow for both the speaker and the word: every word's properties repeat across all its occurrences, so clustering by speaker alone would make them look more certain than they are.

The plain number of sound-alike neighbours shows no effect once these are included (odds ratio 1.02, interval 0.87 to 1.19). So a crowded sound neighbourhood is not the problem; having a more common competitor is. Goldwater, Jurafsky and Manning (2010) asked the same kind of question for older recognizers.

The prediction test shows how much sound adds and where its limits are. Holding out whole word types, so the model meets only words it never trained on, the confusability measures improve gradient boosting's log-loss by 1.3% and the plain list of sounds by 1.2% (both intervals exclude zero). Each adds nothing detectable once the other is in (0.3% and 0.2%, intervals include zero): they are two descriptions of the same information. In the simpler logistic model the gains are smaller and less certain. When speakers rather than words are held out, sound identity seemed to add 1.1% on top of confusability, but that vanishes on unseen words, so it came from memorising individual words.

![Consonant substitutions compared with chance](results/figures/words_similarity_vs_chance.png)

When Whisper replaces one consonant with another, the replacement shares the manner of articulation 42% of the time (23% by chance) and the place 43% of the time (29% by chance). A quarter of consonant swaps differ only in voicing, against 6% by chance. About 9% of word substitutions sound identical to the correct word, such as knight and night, too and to, or mamma and mama. These count as errors even though, judging by dictionary pronunciations, the sounds were right.

Full tables and more figures: [`results/words/SUMMARY.md`](results/words/SUMMARY.md).

### Q3: Whisper's confidence beats the correct transcript

On test-other the predictors scored as follows (MAE, lower is better):

| Predictor | MAE | Better than median |
|---|---|---|
| Guess the training median | 0.121 | |
| Correct-transcript features (length, rarity, coverage) | 0.104 | 13% |
| Whisper's confidence and clip length only | 0.095 | 22% |
| Whisper's output, confidence and clip length | 0.091 | 24% |
| Both together | 0.079 | 34% |

The estimator that never sees the correct transcript beats the one that does by 0.013 (95% interval 0.007 to 0.020, sign-flip p = 0.0002). Most of its advantage, about three quarters, comes from the confidence score and the clip length: those two alone beat the reference-text features by 0.010 (95% interval 0.003 to 0.017, p = 0.006), while Whisper's output text alone is about as weak as the reference text. Averaged per speaker, predicted and actual error rates line up closely (correlation 0.91 across the 33 speakers), though for single clips the fit is modest (correlation 0.62). All models underestimate test-other's average error (predicted 10.9%, actual 13.4%), most likely because test-other is harder than the training data. These results are for gradient boosting, the model fixed in advance. With a plain linear model (ridge regression) the confidence-only predictor still beats the reference-text features (p = 0.04), but the full Whisper-output predictor does not (p = 0.46), so the gain from adding Whisper's output text depends on the model.

![Flagging the worst clips](results/figures/estimate_triage_precision.png)

The practical use is triage. If we flag the 10% of clips with the highest predicted error for human checking, about half of the flagged clips (50%) are truly among the worst 10%. The reference-text predictor manages 37%, and random flagging 10%.

Details: [`results/estimation/SUMMARY.md`](results/estimation/SUMMARY.md).

### Q4: bigger models fix errors but find the same things hard

![WER by model size](results/figures/cross_model_wer.png)

On the same clips, base.en makes 26% fewer errors than tiny.en, with every one of the 33 speakers improving. Small.en makes 32% fewer than base.en, with 32 of 33 speakers improving.

![Clip difficulty across model sizes](results/figures/cross_model_agreement.png)

The same clips stay hard. Clip error rates rank similarly across sizes (Spearman correlation 0.74 between tiny.en and base.en, 0.69 between base.en and small.en), and speaker rankings agree even more closely (0.89 to 0.93). Between 49% and 62% of one model's worst 10% of clips are also in another model's worst 10%, against 10% by chance. At the word level, when base.en gets a word wrong, small.en gets it wrong 57% of the time, against 6.4% for words in general.

The word-level effects from Q2 have nearly the same size for all three models. The odds ratio for frequency, per standard deviation of Zipf frequency (about a 27-fold change in how common a word is), is 0.33, 0.31 and 0.30, and for more-common sound-alikes 1.17, 1.16 and 1.15. The homophone effect is too uncertain on the 33-speaker test set to compare. The confidence-based estimator from Q3, trained on base.en, also works for the other sizes: it beats the constant guess on tiny.en (MAE 0.110 against 0.159) and on small.en (0.076 against 0.090). The reference-text predictor transfers less well and does no better than the constant on small.en.

Details: [`results/cross_model/`](results/cross_model/), including [`WORDS_SUMMARY.md`](results/cross_model/WORDS_SUMMARY.md).

## Limitations

- **One kind of speech.** Everything here is read English audiobooks. Spontaneous, accented or noisy speech may behave differently.
- **One recognizer family.** The three Whisper sizes share training data and design, so their agreement in Q4 is partly expected.
- **Small test set.** Test-other has only 33 speakers, so test intervals are wide.
- **Text, not audio.** All phonetic features describe the words the speaker was meant to say, looked up in a dictionary. They do not measure what the speaker actually said or how the recording sounds. A study with acoustic features might find more.
- **Spelling counts as error.** WER treats "mamma" against "mama" or "Katy" against "Katie" as mistakes, and these are a noticeable share of the highest-error words.
- **Two collection runs.** The training transcripts come from the team's November run with the October transcription tool; the test transcripts come from the new collector. Both use the same model, full precision, decoding settings and confidence definition. They seed Whisper's random sampler with different per-clip formulas, which matters only on clips where Whisper retries at a higher temperature. The old run has no collection manifest. We judged a 15-hour re-collection of the training set not worth the risk to the deadline ([decisions D4 and D13](notes/DECISIONS.md)).
- **Word-type intervals.** In the word-type-grouped test, intervals resample word types but not speakers, so they are a little too narrow. The lower end of the confusability gain is close to zero.
- **Association, not cause.** The word-level effects are associations. Neighbour counts and word length are strongly related, which is why we report the gradient-boosting checks alongside the logistic model.

## What is where

| Path | Contents |
|---|---|
| `src/collect_data.py` | Transcribes LibriSpeech with Whisper and scores WER (GPU) |
| `src/preprocess_data.py` | Adds pronunciations to transcripts |
| `src/features.py`, `src/experiments.py`, `src/visualize.py` | Q1: features, cross-validation, final test, diagnostic figures |
| `src/word_errors.py` | Q2: word alignment, word properties, models, sound confusions |
| `src/estimate_wer.py` | Q3: reference-free WER estimation |
| `src/cross_model.py`, `src/word_cross_model.py` | Q4: clip-level and word-level comparison of model sizes |
| `src/report_figures.py` | The summary figure at the top of this page |
| `src/chart_style.py`, `src/redraw_figures.py` | Shared chart style; redraws every report figure from the result tables (`make figures`) |
| `data/release/` | All Whisper transcripts used in the study, with provenance |
| `results/` | Tables, summaries and figures for every question |
| `tests/` | Unit tests |
| `notes/DECISIONS.md` | Log of design decisions and the alternatives rejected |
| `docs/` | The pipeline runbook and the November check-in archive |

## How to contribute

1. Make a branch for each change, and keep `data/release/` unchanged. New data goes under a new `DATA_ID`.
2. Run `make test` before you push. The GitHub workflow must pass on your pull request.
3. If a change moves any reported number, rerun the matching `make reproduce-...` target and commit the new results together with the code.
4. Record why in `notes/DECISIONS.md`, including the options you rejected.
5. Open a pull request that says what changed and why.

## Project history

The November check-in trained models on features from the correct transcript, held out 20% of the train-other-500 speakers as a test set, and reported an 11.6% improvement over a mean baseline. Three things changed after that. Eshaan rebuilt the pipeline so that every statistic learned from data, such as word rarity and the common sound pairs, is fitted inside each training fold, and the final test is frozen and scored once. Measuring against the median rather than the mean shrank the apparent gain, because the median is the better constant for MAE. And a separate LibriSpeech test split plus three follow-up questions turned the phonetic null result from a dead end into an explanation of where Whisper's errors come from. The November report is preserved in [docs/NOVEMBER_CHECKIN.md](docs/NOVEMBER_CHECKIN.md), and the reasoning behind each later choice is in [notes/DECISIONS.md](notes/DECISIONS.md).
