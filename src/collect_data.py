"""Collect LibriSpeech/Whisper results with a resumable, transactional checkpoint."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
import re
import sqlite3
import time
from contextlib import closing, ExitStack
from importlib.metadata import version
from itertools import islice
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / 'data/raw'
DATASET_REPO = 'openslr/librispeech_asr'
# Immutable revision of the dataset card and parquet files.
DATASET_REVISION = '71cacbfb7e2354c4226d01e70d77d5fca3d04ba1'
DATASET_OPTIONS = {
    'train-other-500': ('other', 'train.500'),
    'test-other': ('other', 'test'),
    'dev-other': ('other', 'validation'),
    'dev-clean': ('clean', 'validation'),
    'test-clean': ('clean', 'test'),
}
EXPECTED_CLIPS = dict(zip(DATASET_OPTIONS, [148688, 2939, 2864, 2703, 2620]))
# base.en is the study model; tiny.en and small.en support the cross-model comparison.
MODEL_OPTIONS = ('tiny.en', 'base.en', 'small.en')
PRECISION_OPTIONS = ('auto', 'fp32')
RAW_COLUMNS = ['audio_id', 'speaker_id', 'chapter_id', 'reference_text',
               'predicted_text', 'wer', 'avg_logprob', 'reference_words',
               'word_errors', 'audio_seconds', 'processing_seconds',
               'substitutions', 'deletions', 'insertions']
SEED = 42
NORMALIZATION = 'whisper_english_with_joined_letter_hyphens_v1'
CONFIDENCE = 'duration-weighted segment avg_logprob'


def average_logprob(segments):
    """Clip confidence: Whisper's segment avg_logprob weighted by segment duration.

    Same definition as the October tool that produced the legacy train-other-500
    transcripts (transcribe_selection.py, commit 01fbd7d), so train and test agree.
    No speech segments means no score (None), rather than perfect confidence.
    """
    weighted = duration = 0.0
    for segment in segments:
        start, end, value = (float(segment[key]) for key in ('start', 'end', 'avg_logprob'))
        if not all(math.isfinite(x) for x in (start, end, value)) or start < 0 or end < start or value > 0:
            raise ValueError('Invalid Whisper confidence segment.')
        weighted += (end - start) * value
        duration += end - start
    return weighted / duration if duration else None


def inference_settings(fp16):
    return {'language': 'en', 'task': 'transcribe', 'fp16': fp16,
            'temperature': [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            'condition_on_previous_text': True}


def normalize_text(text, normalizer):
    # Preserve the historical WER normalization rule.
    return normalizer(re.sub(r'(?<=[A-Za-z])-(?=[A-Za-z])', '', text))


def error_details(reference, prediction, normalizer):
    from jiwer import process_words
    reference = normalize_text(reference, normalizer)
    prediction = normalize_text(prediction, normalizer)
    if not reference.strip():
        raise ValueError('Normalized reference is empty.')
    result = process_words(reference, prediction)
    return {'wer': result.wer,
            'reference_words': result.hits + result.substitutions + result.deletions,
            'word_errors': result.substitutions + result.deletions + result.insertions,
            'substitutions': result.substitutions, 'deletions': result.deletions,
            'insertions': result.insertions}


def calculate_errors(reference, prediction, normalizer):
    # Keep the original interface for existing tests and callers.
    result = error_details(reference, prediction, normalizer)
    return result['wer'], result['reference_words'], result['word_errors']


def select_device(requested, torch, precision='auto'):
    """Return (device, fp16). 'auto' precision uses FP16 on CUDA; 'fp32' never does."""
    if requested not in ('auto', 'cpu', 'cuda'):
        raise ValueError('Device must be auto, cpu or cuda.')
    if precision not in PRECISION_OPTIONS:
        raise ValueError('Precision must be auto or fp32.')
    available = torch.cuda.is_available()
    if requested == 'cuda' and not available:
        raise RuntimeError('CUDA requested but unavailable.')
    device = 'cuda' if requested == 'cuda' or (requested == 'auto' and available) else 'cpu'
    return device, device == 'cuda' and precision == 'auto'


def metadata_path(path):
    return path.with_name(path.name + '.metadata.json')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path, value):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as file:
        json.dump(value, file, indent=2, sort_keys=True, allow_nan=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp, path)


def collect_rows(dataset, transcribe, output_file, config, resume=False):
    """Commit one complete record at a time; publish only a complete CSV.

    SQLite is in the standard library. A transaction avoids torn CSV rows even
    when the transcript contains commas, quotes or newlines. Replay the pinned
    stream on resume and check the committed prefix before skipping inference.
    Run only one collector per output path.
    """
    output_file = Path(output_file)
    checkpoint = output_file.with_name(output_file.name + '.partial.sqlite3')
    sidecar = metadata_path(output_file)
    if output_file.exists():
        raise FileExistsError(output_file)
    if checkpoint.exists() != resume:
        raise ValueError('Use --resume for an existing checkpoint; otherwise start a new output path.')
    if not resume and sidecar.exists():
        raise FileExistsError(sidecar)
    if output_file.with_name(output_file.name + '.partial.csv').exists():
        raise FileExistsError('Legacy partial CSV cannot be safely resumed; preserve it and choose a new output path.')
    output_file.parent.mkdir(parents=True, exist_ok=True)
    expected = config['expected_clips']
    limit = config['limit']
    serialized = json.dumps(config, sort_keys=True, allow_nan=False)
    with closing(sqlite3.connect(checkpoint)) as db:
        if not resume:
            with db:
                db.execute('CREATE TABLE settings (config TEXT NOT NULL)')
                db.execute('INSERT INTO settings VALUES (?)', (serialized,))
                db.execute('CREATE TABLE clips (ordinal INTEGER PRIMARY KEY, audio_id TEXT UNIQUE NOT NULL, row TEXT NOT NULL)')
        else:
            saved = db.execute('SELECT config FROM settings').fetchone()
            if saved is None or saved[0] != serialized:
                raise ValueError('Checkpoint configuration differs; use identical settings or a new output path.')
        committed = db.execute('SELECT COUNT(*) FROM clips').fetchone()[0]
        if committed > expected:
            raise ValueError('Checkpoint exceeds expected size.')
        count = 0
        # Close a partially consumed streaming iterator before publishing. This
        # also releases it when inference is interrupted or raises an error.
        with ExitStack() as cleanup:
            iterator = iter(dataset)
            if callable(getattr(iterator, 'close', None)):
                cleanup.callback(iterator.close)
            stream = islice(iterator, limit) if limit is not None else iterator
            for count, sample in enumerate(stream, 1):
                if count > expected:
                    raise ValueError('Dataset contains more clips than expected.')
                audio_id = str(sample['id'])
                if any(sample.get(key) is None or not str(sample[key]).strip()
                       for key in ('id', 'speaker_id', 'chapter_id', 'text')):
                    raise ValueError('Blank sample ID, speaker or reference.')
                if count <= committed:
                    stored = db.execute('SELECT row FROM clips WHERE ordinal=?', (count,)).fetchone()
                    if stored is None:
                        raise ValueError('Checkpoint has a missing ordinal.')
                    row = json.loads(stored[0])
                    if (str(row['audio_id']), str(row['speaker_id']), str(row['chapter_id']), row['reference_text']) != (
                            audio_id, str(sample['speaker_id']), str(sample['chapter_id']), sample['text']):
                        raise ValueError('Stream differs from committed prefix; cannot safely resume.')
                    continue
                if db.execute('SELECT 1 FROM clips WHERE audio_id=?', (audio_id,)).fetchone():
                    raise ValueError(f'Duplicate audio ID: {audio_id}')
                row = transcribe(sample)
                if set(row) != set(RAW_COLUMNS) or str(row['audio_id']) != audio_id:
                    raise ValueError('Invalid collection output schema or ID.')
                with db:
                    db.execute('INSERT INTO clips VALUES (?, ?, ?)',
                               (count, audio_id, json.dumps(row, allow_nan=False)))
                if count == 1 or count % 100 == 0 or count == expected:
                    print(f'Clip {count:,}/{expected:,} | WER: {row["wer"]:.2%}', flush=True)
        if count != expected or count < committed:
            raise ValueError(f'Incomplete dataset: {count:,}/{expected:,} clips. Checkpoint retained.')
        # Stream the committed rows into a temporary CSV (no full data frame).
        temporary = output_file.with_name(output_file.name + '.tmp')
        speakers, errors, words, wer_sum = set(), 0, 0, 0.0
        with temporary.open('w', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=RAW_COLUMNS)
            writer.writeheader()
            for (payload,) in db.execute('SELECT row FROM clips ORDER BY ordinal'):
                row = json.loads(payload)
                writer.writerow(row)
                speakers.add(str(row['speaker_id']))
                errors += row['word_errors']
                words += row['reference_words']
                wer_sum += row['wer']
            file.flush()
            os.fsync(file.fileno())
        metadata = {'config': config, 'complete': True, 'clips': count,
                    'speakers': len(speakers), 'sha256': sha256(temporary)}
        # Metadata precedes publication; a crash here can be resumed from SQLite.
        if sidecar.exists() and json.loads(sidecar.read_text()) != metadata:
            raise ValueError('Existing collection metadata differs from checkpoint.')
        atomic_json(sidecar, metadata)
        os.link(temporary, output_file)  # atomic, refuses to overwrite
        temporary.unlink()
    checkpoint.unlink()
    print(f'Completed {count:,} clips / {len(speakers):,} speakers. '
          f'Mean clip WER: {wer_sum/count:.2%}; corpus WER: {errors/words:.2%}.')
    return metadata


def collect_data(dataset_name, model_name, limit, output_file, device='auto',
                 resume=False, revision=DATASET_REVISION, precision='auto'):
    output_file = Path(output_file)
    if output_file.exists():
        raise FileExistsError(output_file)
    checkpoint = output_file.with_name(output_file.name + '.partial.sqlite3')
    if checkpoint.exists() != resume:
        raise ValueError('Use --resume for an existing checkpoint; otherwise start a new output path.')
    if not resume and metadata_path(output_file).exists():
        raise FileExistsError(metadata_path(output_file))
    if output_file.with_name(output_file.name + '.partial.csv').exists():
        raise FileExistsError('Legacy partial CSV cannot be safely resumed; choose a new output path.')
    if dataset_name not in DATASET_OPTIONS or model_name not in MODEL_OPTIONS:
        raise ValueError(f'Use a supported LibriSpeech split and one of {MODEL_OPTIONS}.')
    if precision not in PRECISION_OPTIONS:
        raise ValueError('Precision must be auto or fp32.')
    if limit is not None and not 0 < limit <= EXPECTED_CLIPS[dataset_name]:
        raise ValueError('Invalid clip limit.')
    canonical = {f'{split}_{model}_results.csv': split
                 for split in DATASET_OPTIONS for model in MODEL_OPTIONS}
    if output_file.name in canonical and (limit is not None or dataset_name != canonical[output_file.name]):
        raise ValueError('A smoke sample or different split must not use a full-dataset filename.')
    if not re.fullmatch(r'[0-9a-f]{40}', revision):
        raise ValueError('Dataset revision must be an immutable 40-character commit SHA.')
    import numpy as np
    import soundfile as sf
    import torch
    import whisper
    from datasets import load_dataset, Audio
    from whisper.normalizers import EnglishTextNormalizer

    device, fp16 = select_device(device, torch, precision)
    config_name, split = DATASET_OPTIONS[dataset_name]
    settings = inference_settings(fp16)
    config = {'schema_version': 2, 'dataset_repo': DATASET_REPO, 'revision': revision,
              'dataset': dataset_name, 'dataset_config': config_name, 'split': split,
              'model': model_name, 'limit': limit,
              'expected_clips': limit if limit is not None else EXPECTED_CLIPS[dataset_name],
              'device': device, 'inference': settings, 'seed': SEED, 'confidence': CONFIDENCE,
              'normalization': NORMALIZATION, 'collector_sha256': sha256(Path(__file__)),
              'python': platform.python_version(),
              'versions': {name: version(name) for name in
                           ['openai-whisper', 'torch', 'datasets', 'jiwer', 'numpy', 'soundfile']},
              'hardware': torch.cuda.get_device_name(0) if device == 'cuda' else platform.machine(),
              'cuda': torch.version.cuda if device == 'cuda' else None}
    print(f'{dataset_name} | {model_name} | {device} | FP16={fp16}', flush=True)
    dataset = load_dataset(DATASET_REPO, config_name, split=split, streaming=True, revision=revision)
    dataset = dataset.cast_column('audio', Audio(decode=False))
    model = whisper.load_model(model_name, device=device)
    normalizer = EnglishTextNormalizer()

    def transcribe(sample):
        info = sample['audio']
        source = io.BytesIO(info['bytes']) if info['bytes'] is not None else info['path']
        audio, rate = sf.read(source, dtype='float32')
        if audio.ndim == 2:
            audio = audio.mean(axis=1)
        if rate != 16000 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f'Invalid 16 kHz audio: {sample["id"]}')
        # Seed by clip ID so resuming does not change the fallback RNG sequence.
        seed = int.from_bytes(hashlib.sha256(f'{SEED}:{sample["id"]}'.encode()).digest()[:4], 'big')
        torch.manual_seed(seed)
        start = time.perf_counter()
        result = model.transcribe(audio, **{**settings, 'temperature': tuple(settings['temperature'])})
        elapsed = time.perf_counter() - start
        prediction = result['text']
        details = error_details(sample['text'], prediction, normalizer)
        return {'audio_id': str(sample['id']), 'speaker_id': str(sample['speaker_id']),
                'chapter_id': str(sample['chapter_id']), 'reference_text': sample['text'],
                'predicted_text': prediction, **details,
                'avg_logprob': average_logprob(result['segments']),
                'audio_seconds': len(audio)/rate, 'processing_seconds': elapsed}

    return collect_rows(dataset, transcribe, output_file, config, resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASET_OPTIONS, required=True)
    parser.add_argument('--model', default='base.en', choices=MODEL_OPTIONS)
    parser.add_argument('--precision', default='auto', choices=PRECISION_OPTIONS,
                        help='auto: FP16 on CUDA. fp32: match the legacy FP32 train-other-500 transcripts.')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--revision', default=DATASET_REVISION)
    parser.add_argument('--resume', action='store_true', help='Resume an identical interrupted collection.')
    args = parser.parse_args()
    if args.limit is not None and not 0 < args.limit <= EXPECTED_CLIPS[args.dataset]:
        parser.error('--limit must be positive and no greater than the split size.')
    suffix = f'sample_{args.limit}' if args.limit is not None else 'results'
    output = args.output or RAW_DIR / f'{args.dataset}_{args.model}_{suffix}.csv'
    collect_data(args.dataset, args.model, args.limit, output, args.device, args.resume,
                 args.revision, args.precision)


if __name__ == '__main__':
    main()
