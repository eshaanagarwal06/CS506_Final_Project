"""Create a compact presentation-only export of saved independent predictions.

No model fitting; original CSVs and gzip outputs are read-only. Rows are
[audio ID, speaker ID, actual WER, reference-feature prediction,
 reference-free prediction, tiny WER, base WER, small WER, confidence + duration prediction].
"""
from pathlib import Path
import csv
import gzip
import json
import math

ROOT = Path(__file__).resolve().parents[1]
DEST = Path('results/visualizations/showcase/clip_diagnostics.json')
MODELS = ('tiny.en', 'base.en', 'small.en')


def read_rows(path):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rt', encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    indexed = {r['audio_id']: r for r in rows}
    if not rows or len(indexed) != len(rows):
        raise ValueError(f'Empty or duplicate clip IDs in {path}')
    return indexed


def build(root=ROOT):
    pred = read_rows(root/'results/estimation/test_predictions.csv.gz')
    transcripts = [read_rows(root/f'data/release/test-other_{m}_results.csv') for m in MODELS]
    if any(set(r) != set(pred) for r in transcripts):
        raise ValueError('Prediction and transcription clip IDs do not match')
    rows = []
    for aid, p in pred.items():
        records = [r[aid] for r in transcripts]
        speaker = p['speaker_id']
        if any(r['speaker_id'] != speaker for r in records):
            raise ValueError(f'Speaker ID mismatch: {aid}')
        if any(r['reference_text'] != records[1]['reference_text'] for r in records):
            raise ValueError(f'Reference mismatch: {aid}')
        values = [float(p[k]) for k in ('actual_wer', 'reference_text', 'hypothesis_all')]
        values += [float(r['wer']) for r in records]
        values.append(float(p['confidence_only']))
        if any(not math.isfinite(v) or v < 0 for v in values):
            raise ValueError(f'Invalid WER value: {aid}')
        # The prediction CSV is written with six significant digits.
        if not math.isclose(values[0], values[4], rel_tol=5e-6, abs_tol=5e-7):
            raise ValueError(f'Actual WER and base.en mismatch: {aid}')
        rows.append([aid, speaker, *values])
    return rows


def main():
    rows = build()
    (ROOT/DEST).write_text(json.dumps(rows, separators=(',', ':'), ensure_ascii=False)+'\n', encoding='utf-8')
    print(f'Exported {len(rows)} matched clips to {DEST}')


if __name__ == '__main__':
    main()
