# Goal

Turn the CS506 project into a coherent study with an answer worth reporting, by the final report deadline (2026-12-09). Work is local only: commit on local branches, never push.

## The study

"Where does Whisper make mistakes, and can we predict them?" Four linked questions, all on LibriSpeech read speech:

1. Sentences: do phonetic features of the reference transcript predict a clip's WER beyond length, word rarity and dictionary coverage? (the original question, done rigorously, with an independent test set)
2. Words: which reference words does Whisper get wrong? Do sound-based properties (similar-sounding neighbours, homophones, sound classes) matter once word frequency and length are controlled? Which sounds get confused in substitutions?
3. Practical: can WER be estimated without the reference transcript, from Whisper's own output and confidence? How does that compare with the reference-text features?
4. Generality: are the same clips and words hard for Whisper tiny.en, base.en and small.en?

## Current task

See the task list in the session. Phase order: fixes, GPU transcription of test-other, sentence study, word study, reference-free estimation, cross-model, report.

## Done means

- Each question has a result with uncertainty, produced by committed code from committed (or rebuildable) data.
- README reads as a report: question, data, methods, results with figures, limitations, how to reproduce on CPU.
- Tests pass on Windows and the CI configuration is not broken.
- A fresh reviewer has checked the work; majors and minors fixed or explained.
