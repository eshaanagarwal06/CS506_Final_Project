"""Verify the data and derived case file used by Phonetic Lab 3.0. No fitting."""
from pathlib import Path
import csv
import json
import math

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
SITE = RESULTS / 'visualizations' / 'showcase'
MODELS = ('tiny.en', 'base.en', 'small.en')
TABLES = {
    'cross_model/error_overlap.csv': 'given_wrong then_wrong p_b_wrong_given_a_wrong ci_low ci_high p_b_wrong lift',
    'cross_model/error_by_frequency_by_model.csv': 'model label n errors rate ci_low ci_high lo',
    'cross_model/logit_odds_ratios_by_model.csv': 'model term odds_ratio ci_low ci_high',
    'cross_model/top20_wrong_for_all_three.csv': 'word occurrences wrong_for_all_three share_wrong_for_all_three',
    'visualizations/study_v1/development/wer_ranges.csv': 'wer_range clips',
    'visualizations/study_v1/evaluation/wer_ranges.csv': 'wer_range clips',
    'visualizations/study_v1/development/audio_duration_bins.csv': 'left right count',
    'visualizations/study_v1/evaluation/audio_duration_bins.csv': 'left right count',
    'visualizations/study_v1/development/model_metrics.csv': 'model feature_config mae',
    'words/top30_error_words.csv': 'word n substitutions deletions errors rate top_substitution top_substitution_count',
    'words/top30_substitution_pairs.csv': 'ref_word hyp_word count word_occurrences share_of_word_occurrences',
    'words/consonant_confusion_matrix.csv': '',
    'estimation/transfer.csv': 'model_size mae median_baseline_mae',
    'cross_model/difficulty_transfer.csv': 'target_model mae median_baseline_mae',
    'words/error_by_frequency.csv': 'band lo n errors rate ci_low ci_high',
    'words/error_by_density_within_frequency.csv': 'freq_band density_band n rate ci_low ci_high',
    'words/logit_odds_ratios.csv': 'term odds_ratio ci_low ci_high',
    'words/top30_same_sound_substitutions.csv': 'ref_word hyp_word count pronunciation',
    'words/substitution_pronunciation_distance.csv': 'category count share ci_low ci_high',
    'words/consonant_similarity_vs_chance.csv': 'property observed chance obs_ci_low obs_ci_high chance_ci_low chance_ci_high',
    'words/model_deltas.csv': 'grouping model comparison delta_log_loss ci_low ci_high relative_to_control',
    'summary_clip_prediction.csv': 'predictor mae ci_low ci_high',
    'estimation/test_practical.csv': 'model config triage_precision_top10 triage_ci_low triage_ci_high triage_random_expected speaker_mean_pearson mean_predicted_wer mean_actual_wer',
    'estimation/test_metrics.csv': 'model config mae mae_ci_low mae_ci_high pearson',
    'estimation/cv_summary.csv': 'model config mae mae_ci_low mae_ci_high',
    'estimation/test_comparisons.csv': 'model first second delta_mae delta_ci_low delta_ci_high p_value',
    'cross_model/error_summary.csv': 'model clips speakers corpus_wer corpus_wer_ci_low corpus_wer_ci_high',
    'cross_model/agreement.csv': 'model_a model_b worst10_overlap worst10_overlap_chance clip_spearman speaker_spearman',
    'cross_model/paired_reduction.csv': 'from_model to_model relative_wer_reduction speakers_improved speakers',
}
SUMMARY_KEYS = (
    'Guess the training median',
    'Correct transcript: length and word rarity',
    '+ share of words missing from the dictionary',
    '+ phonetic features (sounds, sound pairs, clusters)',
    "Whisper's confidence and clip length only (no reference)",
    "Whisper's output text, confidence and clip length (no reference)",
    "Whisper's output plus the correct-transcript features",
)
CASE_NUMERIC = ('wer', 'reference_words', 'word_errors', 'substitutions', 'deletions', 'insertions')

def require(ok, reason):
    if not ok:
        raise ValueError(reason)

def read(path, fields=''):
    with path.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        require(set(fields.split()) <= set(reader.fieldnames or []), f'Missing fields in {path}')
        rows = list(reader)
    require(rows and all(None not in r and None not in r.values() for r in rows), f'Malformed or empty {path}')
    return rows

def close(a, b, tolerance=1e-7):
    return math.isclose(float(a), float(b), rel_tol=1e-7, abs_tol=tolerance)

def check_interval(rows, center, low, high):
    for row in rows:
        require(float(row[low]) <= float(row[center]) <= float(row[high]), f'Invalid interval: {row}')

def validate_inputs(root=ROOT, cases=None, clip_rows=None):
    results = root / 'results'
    data = {p: read(results / p, f) for p, f in TABLES.items()}
    for stage in ('development','evaluation'):
        prefix=f'visualizations/study_v1/{stage}/'
        ds=read(results/(prefix+'dataset_summary.csv'),'clips speakers mean_wer')[0]
        require(sum(int(r['clips']) for r in data[prefix+'wer_ranges.csv'])==int(ds['clips']),f'{stage}: WER bin count')
        require(sum(int(r['count']) for r in data[prefix+'audio_duration_bins.csv'])==int(ds['clips']),f'{stage}: duration bin count')
    dev=data['visualizations/study_v1/development/model_metrics.csv']
    keys={(r['model'],r['feature_config']) for r in dev}
    require({(m,k) for m in ('ridge','random_forest','hist_gradient_boosting','mlp') for k in ('text_coverage','all')} | {('median','constant')} <= keys,'Missing Q1 model families')
    matrix=data['words/consonant_confusion_matrix.csv']
    require('' in matrix[0] and set(matrix[0])- {''} == {r[''] for r in matrix},'Consonant matrix labels')
    require(all(float(v)>=0 for r in matrix for k,v in r.items() if k!=''),'Negative confusion count')
    for r in data['words/top30_error_words.csv']:
        require(int(r['substitutions'])+int(r['deletions'])==int(r['errors']) and close(int(r['errors'])/int(r['n']),r['rate']), 'Top word rate mismatch')
    for r in data['words/top30_substitution_pairs.csv']:
        require(close(int(r['count'])/int(r['word_occurrences']),r['share_of_word_occurrences']), 'Substitution pair rate mismatch')
    if clip_rows is not None:
        require(all(len(r)==9 and all(math.isfinite(v) and v>=0 for v in r[2:]) for r in clip_rows), 'Diagnostic columns or invalid values')
        require(len(clip_rows)==2939 and len({r[0] for r in clip_rows})==2939 and len({r[1] for r in clip_rows})==33, 'Independent diagnostic sample')
    freq = data['words/error_by_frequency.csv']
    require(sum(int(r['n']) for r in freq) == 4823074, 'Word-token count mismatch with verified release')
    require(all(close(int(r['errors']) / int(r['n']), r['rate'], 1e-10) for r in freq), 'Frequency rates')
    require(any(r['band']=='OOV' for r in freq), 'Missing frequency-list OOV category')
    check_interval(freq,'rate','ci_low','ci_high')
    density = data['words/error_by_density_within_frequency.csv']
    require(len(density)==30 and len({(r['freq_band'],r['density_band']) for r in density})==30, 'Unexpected density grid')
    check_interval([r for r in density if r['rate']!=''],'rate','ci_low','ci_high')
    odds = data['words/logit_odds_ratios.csv']
    require({'log_density','log_more_frequent_neighbours','n_variants','one_homophone_combined'} <= {r['term'] for r in odds}, 'Missing adjusted odds terms')
    check_interval(odds,'odds_ratio','ci_low','ci_high')
    distance = data['words/substitution_pronunciation_distance.csv']
    require(close(sum(float(r['share']) for r in distance),1,1e-10), 'Pronunciation share total')
    require(any(r['category']=='identical pronunciation' for r in distance), 'Missing identical pronunciation category')
    summary = {r['predictor'].strip():r for r in data['summary_clip_prediction.csv']}
    require(set(summary)==set(SUMMARY_KEYS), 'Unexpected combined prediction configurations')
    check_interval(summary.values(),'mae','ci_low','ci_high')
    q1 = [r for r in read(results/'visualizations/study_v1/evaluation/phonetic_increment.csv') if r['status']=='primary_independent']
    require(len(q1)==1,'Expected one primary Q1 independent comparison')
    require(close(summary[SUMMARY_KEYS[2]]['mae'],q1[0]['control_mae']) and close(summary[SUMMARY_KEYS[3]]['mae'],q1[0]['extended_mae']),'Q1 / Q3 summary mismatch')
    q3 = {r['config']:r for r in data['estimation/test_metrics.csv'] if r['model']=='hist_gradient_boosting'}
    for key, config in zip(SUMMARY_KEYS[4:], ('confidence_only','hypothesis_all','upper_bound')):
        require(close(summary[key]['mae'],q3[config]['mae']),f'Summary mismatch: {config}')
    paired = [r for r in data['estimation/test_comparisons.csv'] if r['model']=='hist_gradient_boosting' and r['first']=='reference_text' and r['second']=='hypothesis_all']
    require(len(paired)==1 and close(paired[0]['delta_mae'],float(q3['reference_text']['mae'])-float(q3['hypothesis_all']['mae'])), 'Q3 paired comparison mismatch')
    practical = {r['config']:r for r in data['estimation/test_practical.csv'] if r['model']=='hist_gradient_boosting'}
    require(all(0 <= float(practical[k]['triage_precision_top10']) <= 1 for k in ('reference_text','confidence_only','hypothesis_all')), 'Triage precision')
    check_interval(practical.values(),'triage_precision_top10','triage_ci_low','triage_ci_high')
    model_rows = {r['model']:r for r in data['cross_model/error_summary.csv']}
    require(set(model_rows)==set(MODELS) and all(int(r['clips'])==2939 and int(r['speakers'])==33 for r in model_rows.values()), 'Cross-model sample')
    for r in data['cross_model/paired_reduction.csv']:
        a,b=(float(model_rows[r[k]]['corpus_wer']) for k in ('from_model','to_model'))
        require(close(1-b/a,r['relative_wer_reduction'],1e-9),'Cross-model reduction mismatch')
    for r in data['cross_model/agreement.csv']:
        require(0 <= float(r['worst10_overlap']) <= 1 and close(r['worst10_overlap_chance'],.1),'Agreement range')
    wordfreq = data['cross_model/error_by_frequency_by_model.csv']
    support = {}
    overall = {}
    for m in MODELS:
        rows = [r for r in wordfreq if r['model'] == m]
        support[m] = {r['label']: int(r['n']) for r in rows}
        require(len(rows) == len(support[m]) and 'OOV' in support[m], 'Cross-model frequency support')
        require(all(int(r['n']) > 0 and 0 <= int(r['errors']) <= int(r['n']) and close(int(r['errors'])/int(r['n']), r['rate']) for r in rows), 'Cross-model frequency rate mismatch')
        overall[m] = sum(int(r['errors']) for r in rows) / sum(support[m].values())
    require(all(support[m] == support[MODELS[0]] for m in MODELS), 'Frequency samples not matched')
    check_interval(wordfreq, 'rate', 'ci_low', 'ci_high')
    overlap = data['cross_model/error_overlap.csv']
    require({(r['given_wrong'], r['then_wrong']) for r in overlap} == {(a,b) for a in MODELS for b in MODELS if a != b}, 'Missing ordered word overlaps')
    check_interval(overlap, 'p_b_wrong_given_a_wrong', 'ci_low', 'ci_high')
    for r in overlap:
        require(close(r['p_b_wrong'], overall[r['then_wrong']]) and close(float(r['p_b_wrong_given_a_wrong']) / float(r['p_b_wrong']), r['lift']), 'Conditional word overlap mismatch')
    odds = data['cross_model/logit_odds_ratios_by_model.csv']
    require({(m,t) for m in MODELS for t in ('zipf','log_density','log_more_frequent_neighbours','n_variants')} <= {(r['model'],r['term']) for r in odds}, 'Cross-model odds missing')
    check_interval(odds, 'odds_ratio', 'ci_low', 'ci_high')
    for r in data['cross_model/top20_wrong_for_all_three.csv']:
        n,k = int(r['occurrences']),int(r['wrong_for_all_three'])
        require(n > 0 and 0 <= k <= n and close(k/n, r['share_wrong_for_all_three']), 'Persistent word count mismatch')
    if cases is not None:
        require(len(cases)>=3 and len({c['id'] for c in cases})==len(cases),'Case IDs')
        for model in MODELS:
            source={r['audio_id']:r for r in read(root/f'data/release/test-other_{model}_results.csv')}
            for case in cases:
                row=source[case['id']]; saved=case['models'][model]
                require(row['reference_text']==case['reference'] and row['predicted_text']==saved['predicted_text'],'Case transcript mismatch')
                for key in CASE_NUMERIC:
                    require(close(row[key],saved[key],1e-12),f'Case {key} mismatch')
                require(saved['substitutions']+saved['deletions']+saved['insertions']==saved['word_errors'],'Case edits mismatch')
                require(close(saved['word_errors']/saved['reference_words'],saved['wer'],1e-12),'Case WER mismatch')
    return len(data)

def main():
    cases=json.loads((SITE/'cases.json').read_text(encoding='utf-8'))
    from build_clip_diagnostics import build, DEST
    clip_rows=json.loads((ROOT/DEST).read_text(encoding='utf-8'))
    require(clip_rows==build(ROOT),'Clip diagnostics do not match saved prediction and transcription data')
    count=validate_inputs(ROOT,cases,clip_rows)
    for name in ('index.html','lab.html','sentence-lab.html','narrative.js','narrative.css','cases.json','clip_diagnostics.json','styles.css','dashboard.js','vendor/plotly.min.js'):
        require((SITE/name).is_file(),f'Missing website asset: {name}')
    print(f'PASS Phonetic Lab 3.0: {count} result tables and {len(cases)} verified cross-model examples.')

if __name__=='__main__':
    main()
