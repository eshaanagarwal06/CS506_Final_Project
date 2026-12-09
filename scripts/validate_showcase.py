"""Verify the saved result tables consumed by Phonetic Lab. No training or writes."""
from pathlib import Path
import csv
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results' / 'visualizations'
COMMON = {
    'dataset_summary': 'clips speakers mean_wer median_wer total_audio_hours',
    'wer_ranges': 'wer_range clips',
    'audio_duration_bins': 'left right count',
    'model_metrics': 'model feature_config mae rmse r2 speaker_macro_mae n_clips n_speakers',
    'phonetic_increment': 'control_model control_config extended_model extended_config status control_mae extended_mae delta_mae delta_ci_low delta_ci_high relative_mae_improvement p_value',
    'speaker_phonetic_increment': 'speaker_id n_clips_control n_clips_full mae_control mae_full delta_mae',
    'failure_cases': 'case_type model feature_config audio_id speaker_id actual_wer predicted_wer absolute_error residual reference_text predicted_text',
    'stratified_errors': 'bin n_clips n_speakers mae model feature_config grouping',
}
DEV = {
    'feature_summary': 'feature available_clips mean std min 25% 50% 75% max missing_clips',
    'feature_wer_correlations': 'feature pearson_r available_clips',
    'feature_correlation_matrix': '',
    'fold_metrics': 'model feature_config fold n_val val_speakers mae rmse r2 speaker_macro_mae',
    'add_group': COMMON['phonetic_increment'],
    'remove_group': COMMON['phonetic_increment'],
}

def read(stage, name, fields):
    path = BASE / 'study_v1' / stage / f'{name}.csv'
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        missing = set(fields.split()) - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        rows = list(reader)
    if not rows or any(None in row or None in row.values() for row in rows):
        raise ValueError(f'{path}: empty or malformed CSV')
    return rows

def close(a, b):
    return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-10)

def require(condition, msg):
    if not condition:
        raise ValueError(msg)

def main():
    for stage in ['development', 'evaluation']:
        tables = {name: read(stage, name, fields) for name, fields in (COMMON | (DEV if stage == 'development' else {})).items()}
        s = tables['dataset_summary'][0]
        speakers = tables['speaker_phonetic_increment']
        require(len(tables['dataset_summary']) == 1, f'{stage}: expected one dataset summary')
        require(len({r['speaker_id'] for r in speakers}) == len(speakers) == int(s['speakers']), f'{stage}: speaker count mismatch')
        require(sum(int(r['n_clips_control']) for r in speakers) == int(s['clips']), f'{stage}: speaker clip count mismatch')
        require(sum(int(r['clips']) for r in tables['wer_ranges']) == int(s['clips']), f'{stage}: WER category count mismatch')
        require(all(int(r['n_clips_control']) == int(r['n_clips_full']) and close(float(r['mae_control']) - float(r['mae_full']), r['delta_mae']) for r in speakers), f'{stage}: speaker comparison mismatch')
        require(all(close(float(r['actual_wer'])-float(r['predicted_wer']),r['residual']) and close(abs(float(r['residual'])),r['absolute_error']) for r in tables['failure_cases']), f'{stage}: failure case residual mismatch')
        if stage == 'evaluation':
            primary = [r for r in tables['phonetic_increment'] if r['status'] == 'primary_independent']
            require(len(primary)==1, 'Expected exactly one prespecified independent contrast (not a smoke run)')
            r = primary[0]
            require(close(float(r['control_mae'])-float(r['extended_mae']),r['delta_mae']), 'Independent ΔMAE mismatch')
            require(close(float(r['delta_mae'])/float(r['control_mae']), r['relative_mae_improvement']), 'Independent relative improvement mismatch')
            lookup = {(x['model'],x['feature_config']):x for x in tables['model_metrics']}
            require(close(lookup[(r['control_model'],r['control_config'])]['mae'],r['control_mae']) and close(lookup[(r['extended_model'],r['extended_config'])]['mae'],r['extended_mae']), 'Independent contrast does not match model metrics')
            require(0<=float(r['p_value'])<=1 and float(r['delta_ci_low'])<=float(r['delta_ci_high']), 'Invalid independent interval or p-value')
            print(f'  Primary ΔMAE = {r["delta_mae"]}; p = {r["p_value"]}')
        else:
            matrix = tables['feature_correlation_matrix']
            require('' in matrix[0] and set(matrix[0])-{''} == {r[''] for r in matrix}, 'Unexpected correlation matrix labels')
        print(f'PASS {stage}: {len(tables)} tables, {s["clips"]} clips, {s["speakers"]} speakers')
    for p in ['index.html','styles.css','dashboard.js','vendor/plotly.min.js']:
        require((BASE/'showcase'/p).is_file(), f'Missing website file: {p}')
    from validate_narrative import main as validate_narrative
    validate_narrative()
    print('PASS showcase files. No data modified.')

if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as exc:
        print(f'FAIL: {exc}', file=sys.stderr)
        sys.exit(1)
