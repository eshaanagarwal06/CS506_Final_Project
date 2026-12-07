# Goal

Turn the CS506 project into a coherent study with an answer worth reporting, by the final report deadline (2026-12-09). Work is local only: commit on local branches, never push.

## The study

"Where does Whisper make mistakes, and can we predict them?" Four linked questions, all on LibriSpeech read speech:

1. Sentences: do phonetic features of the reference transcript predict a clip's WER beyond length, word rarity and dictionary coverage? (the original question, done rigorously, with an independent test set)
2. Words: which reference words does Whisper get wrong? Do sound-based properties (similar-sounding neighbours, homophones, sound classes) matter once word frequency and length are controlled? Which sounds get confused in substitutions?
3. Practical: can WER be estimated without the reference transcript, from Whisper's own output and confidence? How does that compare with the reference-text features?
4. Generality: are the same clips and words hard for Whisper tiny.en, base.en and small.en?

## Status (2026-12-05)

Done. All four questions have results (D8 to D11, revised by D13 and D14), the README is the report (D12), two review rounds are addressed (notes/reviews/), and `make reproduce` was verified end to end (D15). Remaining for the team: the presentation video link, and deciding what to push.

## Done means

- Each question has a result with uncertainty, produced by committed code from committed (or rebuildable) data.
- README reads as a report: question, data, methods, results with figures, limitations, how to reproduce on CPU.
- Tests pass on Windows and the CI configuration is not broken.
- A fresh reviewer has checked the work; majors and minors fixed or explained.
