# Released transcription data

Everything the study needs from the GPU is here, so every result can be rebuilt on a CPU (`make reproduce`).

| File | What it is |
| --- | --- |
| `train-other-500_base.en_results.csv` | Whisper `base.en` transcripts of all 148,688 LibriSpeech train-other-500 clips (1,166 speakers), with per-clip WER, word-error counts, Whisper's confidence (`avg_logprob`) and audio duration. Made in November 2026 with OpenAI Whisper, FP32, default decoding, on an RTX 5060 Ti, with the October transcription tool's settings (`transcribe_selection.py`, commit 01fbd7d on `main`; the November script itself, which also wrote the WER columns, is not in the repository): per-clip seed `(506 + first 4 SHA-256 bytes of the audio id) mod 2^32`, confidence = duration-weighted mean of the segments' `avg_logprob`. All 3,000 clips it shares with the October confidence study match that tool's output to the last digit. It predates the collection manifest, so it has no `.metadata.json`; the strict audit treats it as historical data. |
| `test-other_<model>_results.csv` | Transcripts of all 2,939 LibriSpeech test-other clips (33 speakers, disjoint from training) by `tiny.en`, `base.en` and `small.en`, made with `src/collect_data.py --precision fp32`: same model, FP32, default decoding and duration-weighted confidence as the training transcripts. The per-clip seed formula differs (`SHA-256 of "42:<audio id>"`); it only matters for clips where Whisper falls back to sampling at a higher temperature. Adds substitution, deletion and insertion counts. |
| `test-other_<model>_results.csv.metadata.json` | Collection manifest: dataset revision, model, device, precision, decoding settings, software versions, collector hash, row count and file hash. `preprocess_data.py` verifies it, including recomputing every WER from the transcripts. |

WER is a fraction (0.10 = 10%) computed after Whisper's English text normalizer, with hyphens between letters removed. Reference transcripts come from the [LibriSpeech ASR corpus](https://www.openslr.org/12/) (Panayotov, Chen, Povey and Khudanpur, ICASSP 2015), Hugging Face revision `71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`, licensed CC BY 4.0.

The `collector_sha256` in each manifest is the hash of `src/collect_data.py` as it was on disk during collection: a Windows checkout with CRLF line endings. Hash a CRLF copy of that file to check it.
