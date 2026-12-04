
import argparse
import io
import re
import time

from itertools import islice
from pathlib import Path


# ========== SETTINGS ==========

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"

DATASET_OPTIONS = {
    "train-other-500": ("other", "train.500"),
    "dev-other": ("other", "validation"),
    "dev-clean": ("clean", "validation"),
    "test-other": ("other", "test"),
    "test-clean": ("clean", "test"),
}

RAW_COLUMNS = [
    "audio_id",
    "speaker_id",
    "chapter_id",
    "reference_text",
    "predicted_text",
    "wer",
    "avg_logprob",
    "reference_words",
    "word_errors",
    "audio_seconds",
    "processing_seconds",
]


# ========== TEXT NORMALIZATION ==========

def normalize_text(text, normalizer):
    # Remove hyphens between letters before normalizing.
    text = re.sub(r"(?<=[A-Za-z])-(?=[A-Za-z])", "", text)

    return normalizer(text)


def calculate_errors(reference, prediction, normalizer):
    from jiwer import process_words

    reference = normalize_text(reference, normalizer)
    prediction = normalize_text(prediction, normalizer)

    # Calculate word-level recognition errors.
    result = process_words(reference, prediction)

    reference_words = (
        result.hits
        + result.substitutions
        + result.deletions
    )

    word_errors = (
        result.substitutions
        + result.deletions
        + result.insertions
    )

    if reference_words == 0:
        raise ValueError("Normalized reference is empty.")

    return result.wer, reference_words, word_errors


# ========== DATA COLLECTION ==========

def collect_data(dataset_name, model_name, limit, output_file):
    # Prevent accidental replacement of existing datasets.
    if output_file.exists():
        raise FileExistsError(
            f"Output file already exists: {output_file}"
        )

    checkpoint_file = output_file.with_name(
        output_file.name + ".partial.csv"
    )

    if checkpoint_file.exists():
        raise FileExistsError(
            f"Existing checkpoint found: {checkpoint_file}"
        )

    # Import collection dependencies only when needed.
    import pandas as pd
    import soundfile as sf
    import whisper

    from datasets import load_dataset, Audio
    from whisper.normalizers import EnglishTextNormalizer

    output_file.parent.mkdir(parents=True, exist_ok=True)

    config, split = DATASET_OPTIONS[dataset_name]

    # Stream recordings instead of downloading the entire dataset.
    dataset = load_dataset(
        "openslr/librispeech_asr",
        config,
        split=split,
        streaming=True,
    )

    dataset = dataset.cast_column(
        "audio",
        Audio(decode=False),
    )

    print(f"Dataset: {dataset_name}")
    print(f"Whisper model: {model_name}")

    model = whisper.load_model(model_name)
    normalizer = EnglishTextNormalizer()

    results = []

    # Process each audio recording.
    for i, sample in enumerate(islice(dataset, limit)):

        reference = sample["text"]
        audio_info = sample["audio"]

        if audio_info["bytes"] is not None:
            audio_source = io.BytesIO(audio_info["bytes"])
        else:
            audio_source = audio_info["path"]

        audio, sample_rate = sf.read(
            audio_source,
            dtype="float32",
        )

        # Convert stereo recordings to mono if necessary.
        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if sample_rate != 16000:
            raise ValueError("Expected 16 kHz audio.")

        audio_seconds = len(audio) / sample_rate

        # Generate the Whisper transcription.
        start_time = time.perf_counter()

        transcription = model.transcribe(
            audio,
            language="en",
            fp16=False,
        )

        processing_seconds = time.perf_counter() - start_time

        prediction = transcription["text"]

        error, reference_words, word_errors = calculate_errors(
            reference,
            prediction,
            normalizer,
        )

        # Store average segment confidence for reference only.
        logprobs = [
            segment["avg_logprob"]
            for segment in transcription["segments"]
            if "avg_logprob" in segment
        ]

        avg_logprob = (
            sum(logprobs) / len(logprobs)
            if logprobs else None
        )

        results.append({
            "audio_id": sample["id"],
            "speaker_id": sample["speaker_id"],
            "chapter_id": sample["chapter_id"],
            "reference_text": reference,
            "predicted_text": prediction,
            "wer": error,
            "avg_logprob": avg_logprob,
            "reference_words": reference_words,
            "word_errors": word_errors,
            "audio_seconds": audio_seconds,
            "processing_seconds": processing_seconds,
        })

        print(
            f"Clip {i + 1}/{limit or 'all'} | "
            f"WER: {error:.2%}"
        )

        # Save intermediate results every 250 clips.
        if (i + 1) % 250 == 0:
            pd.DataFrame(
                results,
                columns=RAW_COLUMNS,
            ).to_csv(checkpoint_file, index=False)

    # Save the completed dataset.
    df = pd.DataFrame(results, columns=RAW_COLUMNS)

    if df.empty:
        raise ValueError("No audio clips were collected.")

    df.to_csv(output_file, index=False)

    # Remove the temporary checkpoint after successful completion.
    if checkpoint_file.exists():
        checkpoint_file.unlink()

    corpus_wer = (
        df["word_errors"].sum()
        / df["reference_words"].sum()
    )

    print("\n--- COLLECTION SUMMARY ---")
    print(f"Total clips: {len(df):,}")
    print(f"Unique speakers: {df['speaker_id'].nunique():,}")
    print(f"Mean clip WER: {df['wer'].mean():.2%}")
    print(f"Corpus WER: {corpus_wer:.2%}")
    print(f"Clips with errors: {(df['wer'] > 0).sum():,}")
    print(f"\nResults saved to {output_file}")


# ========== COMMAND-LINE ARGUMENTS ==========

def main():
    parser = argparse.ArgumentParser(
        description="Collect LibriSpeech transcription results using Whisper."
    )

    parser.add_argument(
        "--dataset",
        choices=DATASET_OPTIONS,
        required=True,
        help="LibriSpeech dataset to process.",
    )

    parser.add_argument(
        "--model",
        default="base.en",
        help="Whisper model to use.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of clips to process.",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional output CSV path.",
    )

    args = parser.parse_args()

    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be greater than zero.")

    if args.output is not None:
        output_file = args.output
    elif args.limit is not None:
        output_file = RAW_DIR / (
            f"{args.dataset}_{args.model}_"
            f"sample_{args.limit}.csv"
        )
    else:
        output_file = RAW_DIR / (
            f"{args.dataset}_{args.model}_results.csv"
        )

    collect_data(
        args.dataset,
        args.model,
        args.limit,
        output_file,
    )


if __name__ == "__main__":
    main()
