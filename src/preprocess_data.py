"""Extract reference phonemes, validate transcription records and audit final datasets."""
import argparse
import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from collect_data import (DATASET_OPTIONS, DATASET_REPO, EXPECTED_CLIPS, MODEL_OPTIONS,
                          RAW_COLUMNS, SEED, NORMALIZATION, inference_settings,
                          error_details, metadata_path, sha256)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / 'data/raw'
PROCESSED_DIR = ROOT / 'data/processed'
OUTPUT = ROOT / 'results/data_audit.csv'
VOWELS = set("AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW".split())
CONSONANTS = set("B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH".split())
VALID_PHONEMES = VOWELS | CONSONANTS
LEGACY_COLUMNS = RAW_COLUMNS[:11]
ERROR_COLUMNS = ['substitutions', 'deletions', 'insertions']
PHONE_COLUMNS = ['phonemes', 'word_phonemes', 'num_phonemes', 'g2p_words', 'unresolved_words']


# ========== PHONEME EXTRACTION ==========

WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")

# Loaded on first use, since both take a few seconds
_cmu = None
_g2p = None


def load_g2p():
    """Load g2p-en's neural pronunciation model without NLTK data files.

    pronounce_word only calls g2p-en for words missing from CMUdict. For such a
    single word, G2p.__call__ reduces to G2p.predict, so we call predict directly.
    This skips NLTK's CMUdict corpus (used only by the constructor's lookup
    table) and NLTK's POS tagger (used only by __call__), so pronunciations no
    longer depend on NLTK downloads, which some networks block. On the 27,676
    out-of-dictionary words in train-other-500 this gives exactly the same
    pronunciations as the full G2p() pipeline.
    """
    import g2p_en.g2p as module
    from types import SimpleNamespace

    original = module.cmudict
    module.cmudict = SimpleNamespace(dict=dict)  # empty lookup table; predict() ignores it
    try:
        return module.G2p()
    finally:
        module.cmudict = original


@lru_cache(maxsize=None)
def pronounce_word(word):
    global _cmu, _g2p

    if _cmu is None:
        import cmudict

        _cmu = cmudict.dict()

    if word in _cmu:
        phones = _cmu[word][0]
        source = "cmudict"

    else:
        if _g2p is None:
            _g2p = load_g2p()

        predicted = _g2p.predict(word)

        phones = [
            phone for phone in predicted
            if isinstance(phone, str)
            and re.sub(r"\d", "", phone) in VALID_PHONEMES
        ]

        source = "g2p" if phones else "unresolved"

    # Drop stress markers: "AH0" -> "AH"
    phones = [re.sub(r"\d", "", phone) for phone in phones]

    return phones, source


def extract_phonemes(text):
    words = WORD_PATTERN.findall(str(text).lower())

    phonemes = []
    word_phonemes = []
    g2p_words = []
    unresolved_words = []

    for word in words:
        phones, source = pronounce_word(word)

        phonemes.extend(phones)
        word_phonemes.append(" ".join(phones))

        if source == "g2p":
            g2p_words.append(word)
        elif source == "unresolved":
            unresolved_words.append(word)

    return {
        "phonemes": " ".join(phonemes),
        # Same phonemes with word boundaries kept, e.g. "DH AH | K AE T"
        "word_phonemes": " | ".join(word_phonemes),
        "num_phonemes": len(phonemes),
        "g2p_words": ", ".join(g2p_words),
        "unresolved_words": ", ".join(unresolved_words),
    }


def add_phonemes(df):
    """Return a copy of df with phoneme columns built from reference_text."""
    phoneme_columns = pd.DataFrame(
        [extract_phonemes(text) for text in df["reference_text"]],
        index=df.index,
    )

    df = df.drop(columns=phoneme_columns.columns, errors="ignore")
    return pd.concat([df, phoneme_columns], axis=1)


def print_summary(df):
    print("\n--- PHONEME COMPLETION ---")
    print("Total clips:", len(df))
    print("Clips using G2P:", (df["g2p_words"] != "").sum())
    print("Clips with unresolved words:", (df["unresolved_words"] != "").sum())

    vocabulary = {
        word.strip()
        for entry in df["g2p_words"] if entry
        for word in entry.split(",")
    }
    print("Unique words pronounced with G2P:", len(vocabulary))


# ========== DATA VALIDATION ==========

def read_csv(path):
    return pd.read_csv(path, keep_default_na=False,
                       dtype={'audio_id': str, 'speaker_id': str, 'chapter_id': str})


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_raw(df, require_breakdown=False, verify_transcripts=False):
    """Validate all observations; never silently drop or cap WER."""
    missing = set(LEGACY_COLUMNS) - set(df)
    require(not missing, f'Missing raw columns: {sorted(missing)}')
    require(not df.empty, 'Input dataset is empty.')
    for col in ['audio_id', 'speaker_id', 'chapter_id', 'reference_text']:
        require(not df[col].isna().any() and not df[col].astype(str).str.strip().eq('').any(),
                f'Blank {col}.')
    require(not df.audio_id.duplicated().any(), 'Duplicate audio IDs.')
    require(not df.predicted_text.isna().any(), 'Missing prediction; empty strings are valid.')
    wer = pd.to_numeric(df.wer, errors='coerce')
    require(np.isfinite(wer).all() and wer.ge(0).all(), 'Invalid WER values.')
    count_cols = ['reference_words', 'word_errors']
    present = set(ERROR_COLUMNS) & set(df)
    require(not present or present == set(ERROR_COLUMNS), 'Incomplete word-error breakdown.')
    require(not require_breakdown or bool(present), 'Missing word-error breakdown.')
    if present:
        count_cols += ERROR_COLUMNS
    counts = df[count_cols].apply(pd.to_numeric, errors='coerce')
    require(np.isfinite(counts.to_numpy()).all() and counts.ge(0).all().all()
            and counts.mod(1).eq(0).all().all() and counts.reference_words.gt(0).all(),
            'Invalid word-error counts.')
    require(np.isclose(wer, counts.word_errors / counts.reference_words, rtol=0, atol=1e-10).all(),
            'WER does not match recorded word-error counts.')
    if present:
        require(counts[ERROR_COLUMNS].sum(axis=1).eq(counts.word_errors).all(),
                'Word-error breakdown does not sum to word_errors.')
        require((counts.substitutions + counts.deletions).le(counts.reference_words).all(),
                'Substitutions plus deletions exceed reference length.')
    for col in ['audio_seconds', 'processing_seconds']:
        values = pd.to_numeric(df[col], errors='coerce')
        require(np.isfinite(values).all() and (values.gt(0).all() if col == 'audio_seconds' else values.ge(0).all()),
                f'Invalid {col}.')
    confidence = df.avg_logprob.astype(str).str.strip()
    require(np.isfinite(pd.to_numeric(confidence[confidence.ne('')], errors='coerce')).all(),
            'Invalid avg_logprob.')
    if verify_transcripts:
        from whisper.normalizers import EnglishTextNormalizer
        normalizer = EnglishTextNormalizer()
        for row in df.itertuples(index=False):
            actual = error_details(row.reference_text, row.predicted_text, normalizer)
            require(all(np.isclose(float(getattr(row, c)), actual[c], rtol=0, atol=1e-10)
                        for c in ['wer', *count_cols]), f'Transcript/count mismatch: {row.audio_id}')


def verify_collection(path, df, preliminary=False, expected_dataset=None):
    """Check raw provenance and completeness; legacy data require explicit opt-in."""
    sidecar = metadata_path(path)
    if not sidecar.is_file():
        require(preliminary, f'Missing collection metadata: {sidecar}. Use --preliminary only for historical data.')
        validate_raw(df)
        return None
    meta = json.loads(sidecar.read_text())
    config = meta['config']
    dataset = config['dataset']
    require(dataset in DATASET_OPTIONS, 'Unknown dataset in collection metadata.')
    config_name, split = DATASET_OPTIONS[dataset]
    require(meta.get('complete') is True and config['schema_version'] == 2 and
            config['dataset_repo'] == DATASET_REPO and config['model'] in MODEL_OPTIONS and
            config['dataset_config'] == config_name and config['split'] == split and
            re.fullmatch(r'[0-9a-f]{40}', config['revision']) is not None,
            'Invalid collection metadata.')
    fp16 = (config.get('inference') or {}).get('fp16')
    require(config.get('device') in ('cpu', 'cuda') and fp16 in (True, False) and
            (config.get('device') == 'cuda' or not fp16) and
            config.get('inference') == inference_settings(fp16) and
            config.get('normalization') == NORMALIZATION and config.get('seed') == SEED and
            bool(config.get('versions')) and bool(config.get('python')) and
            re.fullmatch(r'[0-9a-f]{64}', config.get('collector_sha256', '')) is not None,
            'Missing or inconsistent collection protocol.')
    limit = config['limit']
    expected = EXPECTED_CLIPS[dataset] if limit is None else limit
    require(isinstance(expected, int) and 0 < expected <= EXPECTED_CLIPS[dataset] and
            config['expected_clips'] == expected == meta['clips'] == len(df), 'Incomplete dataset or metadata count mismatch.')
    require(meta['speakers'] == df.speaker_id.nunique() and meta['sha256'] == sha256(path),
            'Collection metadata does not match raw CSV.')
    if expected_dataset is not None:
        require(dataset == expected_dataset, 'Dataset split differs from expected split.')
    if not preliminary:
        require(dataset in ('train-other-500', 'test-other') and limit is None,
                'Only complete final splits are allowed; use --preliminary for smoke samples.')
    validate_raw(df, require_breakdown=True, verify_transcripts=True)
    return config


def validate_phonemes(df):
    """Match the downstream feature tokenizer and reject unusable pronunciations."""
    require(set(PHONE_COLUMNS) <= set(df), 'Missing phoneme columns.')
    for row in df[['audio_id', 'reference_text', *PHONE_COLUMNS]].itertuples(index=False):
        words = WORD_PATTERN.findall(str(row.reference_text).lower())
        groups = [group.split() for group in str(row.word_phonemes).split('|')]
        phones = [phone for group in groups for phone in group]
        fallback = Counter(w.strip().lower() for w in str(row.g2p_words).split(',') if w.strip())
        valid = (bool(words) and len(words) == len(groups) and all(groups)
                 and not str(row.unresolved_words).strip() and not (set(phones) - VALID_PHONEMES)
                 and phones == str(row.phonemes).split() and len(phones) == row.num_phonemes
                 and not (fallback - Counter(words)))
        require(valid, f'Unresolved or inconsistent pronunciation: {row.audio_id}')


def validate_separation(train, test):
    require(not (set(train.audio_id) & set(test.audio_id)), 'Training/test audio ID overlap.')
    require(not (set(train.speaker_id) & set(test.speaker_id)), 'Training/test speaker overlap.')


def validate_alignment(raw, processed):
    require(not processed.audio_id.duplicated().any() and
            set(raw.audio_id) == set(processed.audio_id), 'Raw/processed audio IDs differ.')
    require(set(raw.columns) <= set(processed), 'Raw metadata missing in processed dataset.')
    a = raw.set_index('audio_id').sort_index()
    b = processed.set_index('audio_id').loc[a.index]
    for col in a:
        if col in ['wer', 'avg_logprob', 'audio_seconds', 'processing_seconds',
                   'reference_words', 'word_errors', *ERROR_COLUMNS]:
            # Empty confidence is intentional, so compare numeric values with equal_nan.
            equal = np.isclose(pd.to_numeric(a[col], errors='coerce'),
                               pd.to_numeric(b[col], errors='coerce'), rtol=0, atol=1e-10, equal_nan=True)
        else:
            equal = a[col].eq(b[col])
        require(bool(np.all(equal)), f'Raw/processed {col} mismatch.')


def same_protocol(train_config, test_config):
    # Dataset identity and row counts must differ; inference protocol must not.
    keys = ['schema_version', 'dataset_repo', 'revision', 'model', 'device', 'inference',
            'normalization', 'seed', 'python', 'versions', 'hardware', 'cuda', 'collector_sha256']
    require(all(train_config[k] == test_config[k] for k in keys),
            'Training and test collection protocols differ.')


def validate_feature_artifacts(directory, train):
    """Optional post-feature audit. Does not fit or load independent test features."""
    folds = read_csv(directory / 'fold_assignments.csv')
    require(set(['audio_id', 'speaker_id', 'fold']) <= set(folds), 'Missing fold columns.')
    require(not folds.audio_id.duplicated().any() and set(folds.audio_id) == set(train.audio_id),
            'Fold IDs do not cover training data exactly once.')
    require(folds.set_index('audio_id').speaker_id.sort_index().equals(
            train.set_index('audio_id').speaker_id.sort_index()), 'Fold speaker IDs differ.')
    require(set(folds.fold) == set(range(5)) and folds.groupby('speaker_id').fold.nunique().max() == 1,
            'Invalid five-fold speaker grouping.')
    for fold in range(5):
        # features.py writes these at root; experiments.py writes them under feature_states.
        path = directory / f'fold_{fold}_state.json'
        if not path.exists():
            path = directory / 'feature_states' / path.name
        state = json.loads(path.read_text())
        require(state['fit_rows'] == int(folds.fold.ne(fold).sum()) and len(state['top_bigrams']) == 20,
                f'Fold {fold} state has inconsistent training size or vocabulary.')
    full_path = directory / 'full_train_state.json'
    if not full_path.exists():
        full_path = directory / 'final_train_state.json'
    if full_path.exists():
        state = json.loads(full_path.read_text())
        require(state['fit_rows'] == len(train), 'Full-training state row count differs.')
    groups_path = directory / 'feature_groups.json'
    if groups_path.exists():
        groups = json.loads(groups_path.read_text())
        # features.py stores the full-training allowlist; experiments.py stores each fold.
        configurations = [groups] if 'all' in groups else [groups[str(f)] for f in range(5)]
        forbidden = set(RAW_COLUMNS) | set(PHONE_COLUMNS)
        for group in configurations:
            require(len(group['all']) == len(set(group['all'])) == 76 and
                    not (set(group['all']) & (forbidden - {'num_phonemes'})),
                    'Expected 76 distinct reference-only predictors.')
    else:
        raise ValueError('Missing feature_groups.json.')


# ========== DATA AUDIT ==========

def validate_data(preliminary=False, train_raw=None, train_processed=None,
                  test_raw=None, test_processed=None, features_dir=None, report_path=OUTPUT):
    checks = []

    def record(name, status, details):
        checks.append({'check': name, 'status': status, 'details': details})
        print(f'{status:7} | {name}: {details}')

    datasets = {}
    configs = {}
    pairs = [('train-other-500', train_raw, train_processed)]
    if not preliminary or test_raw is not None or test_processed is not None:
        pairs.append(('test-other', test_raw, test_processed))
    else:
        record('Independent test', 'INFO', 'Not audited in preliminary mode; required for final evaluation.')
    for split, raw_path, processed_path in pairs:
        raw_path = Path(raw_path or RAW_DIR / f'{split}_base.en_results.csv')
        processed_path = Path(processed_path or PROCESSED_DIR / f'{split}_base.en_processed.csv.gz')
        try:
            raw = read_csv(raw_path)
            config = verify_collection(raw_path, raw, preliminary, split)
            record(f'{split} raw validation', 'PASS', f'{len(raw):,} clips / {raw.speaker_id.nunique():,} speakers')
            if config is None:
                record(f'{split} provenance', 'WARNING', 'Historical raw file; no collection manifest or transcript-level recheck.')
                if len(raw) != EXPECTED_CLIPS[split]:
                    record(f'{split} completeness', 'WARNING', 'Preliminary subset; not a complete final split.')
            else:
                record(f'{split} provenance', 'PASS', 'Manifest, hash, row counts and transcript errors verified.')
            if split == 'train-other-500':
                record('Training WER above 100%', 'INFO', f'{int(pd.to_numeric(raw.wer).gt(1).sum())} valid clips retained.')
            processed = read_csv(processed_path)
            validate_raw(processed, require_breakdown=config is not None)
            validate_alignment(raw, processed)
            validate_phonemes(processed)
            record(f'{split} processed validation', 'PASS', 'IDs, raw metadata, phonemes and word boundaries verified.')
            datasets[split], configs[split] = processed, config
        except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
            record(f'{split} validation', 'FAIL', str(exc))
    if len(datasets) == 2:
        try:
            validate_separation(datasets['train-other-500'], datasets['test-other'])
            record('Independent speaker/audio separation', 'PASS', 'No overlap.')
            if all(configs.values()):
                same_protocol(configs['train-other-500'], configs['test-other'])
                record('Shared collection protocol', 'PASS', 'Dataset revision, settings and environment agree.')
            else:
                record('Shared collection protocol', 'WARNING', 'Historical data cannot establish identical protocol.')
        except (ValueError, KeyError) as exc:
            record('Independent dataset validation', 'FAIL', str(exc))
    if features_dir is not None:
        try:
            validate_feature_artifacts(Path(features_dir), datasets['train-other-500'])
            record('Development feature artifacts', 'PASS', 'Five grouped folds, state sizes and 76-feature schema verified.')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            record('Development feature artifacts', 'FAIL', str(exc))
    else:
        record('Development feature artifacts', 'INFO', 'Run features.py to verify fold-local fitting and feature matrices; no legacy feature files required.')
    record('Evaluation protocol', 'INFO', 'Train-only learned transformations; test-other reserved for frozen evaluation. Audit checks integrity, not model performance.')
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(report_path, index=False)
    print(f'Audit saved to {report_path}')
    return int(any(c['status'] == 'FAIL' for c in checks))


# ========== PREPROCESSING ENTRY POINT ==========

def preprocess_data(input_file, output_file, preliminary=False):
    input_file, output_file = Path(input_file), Path(output_file)
    if output_file.exists():
        raise FileExistsError(f'Output file already exists: {output_file}')
    require('.partial' not in input_file.name and not input_file.name.endswith('.tmp'),
            'Cannot preprocess an unfinished collection.')
    df = read_csv(input_file)
    config = verify_collection(input_file, df, preliminary)
    final_names = {f'{split}_base.en_processed.csv{ext}': split
                   for split in ('train-other-500', 'test-other') for ext in ('', '.gz')}
    if config is not None and output_file.name in final_names:
        require(config['limit'] is None and config['dataset'] == final_names[output_file.name],
                'A smoke sample or different split must not use a final processed filename.')
    # Preserve reference spelling and the established feature tokenizer.
    # Whisper-normalized reference/prediction are used only to verify WER.
    processed = add_phonemes(df)
    validate_phonemes(processed)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temp = output_file.with_name(output_file.name + '.tmp')
    try:
        processed.to_csv(temp, index=False, compression='gzip' if output_file.suffix == '.gz' else None)
        # Windows only allows fsync on a handle opened for writing.
        with temp.open('r+b') as file:
            os.fsync(file.fileno())
        os.link(temp, output_file)  # publish complete file without overwriting
    finally:
        temp.unlink(missing_ok=True)
    print_summary(processed)
    print(f'Results saved to {output_file}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--preliminary', action='store_true', help='Allow historical or limited smoke data; never final evidence.')
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    for flag in ['train-raw', 'train-processed', 'test-raw', 'test-processed', 'features-dir', 'report']:
        parser.add_argument(f'--{flag}', type=Path)
    args = parser.parse_args()
    audit_options = [args.train_raw, args.train_processed, args.test_raw, args.test_processed, args.features_dir, args.report]
    if args.validate_only:
        if args.input is not None or args.output is not None:
            parser.error('--validate-only cannot be combined with --input or --output.')
        return validate_data(args.preliminary, args.train_raw, args.train_processed,
                             args.test_raw, args.test_processed, args.features_dir, args.report or (OUTPUT.with_name('data_audit_preliminary.csv') if args.preliminary else OUTPUT))
    if args.input is None or args.output is None or any(audit_options):
        parser.error('Provide --input and --output, or use --validate-only with audit options.')
    preprocess_data(args.input, args.output, args.preliminary)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
