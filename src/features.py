"""Reference-only features with training-fold-specific corpus statistics."""
import argparse
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
N_FOLDS = 5
TOP_BIGRAMS = 20
RARE_WORD_MAX_COUNT = 5
VOWELS = set('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
CONSONANTS = set('B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH'.split())
PHONEMES = sorted(VOWELS | CONSONANTS)
WORD_PATTERN = re.compile(r"[a-z]+(?:'[a-z]+)?")
META = ['audio_id', 'speaker_id', 'wer']
REQUIRED = META + ['reference_text', 'word_phonemes', 'g2p_words', 'unresolved_words']
TEXT_FIXED = ['num_words', 'avg_word_length', 'max_word_length', 'std_word_length', 'lexical_diversity']
TEXT_LEARNED = ['mean_word_surprisal', 'rare_word_ratio']
COVERAGE = ['g2p_word_ratio']
STRUCTURE = ['phonemes_per_word', 'max_phonemes_per_word', 'syllables_per_word',
             'vowel_ratio', 'clusters_per_word', 'max_cluster_length']
UNIGRAMS = [f'ph_{p}' for p in PHONEMES]
DIVERSITY = ['phoneme_entropy', 'bigram_entropy', 'mean_bigram_surprisal']
FIXED = TEXT_FIXED + COVERAGE + STRUCTURE + UNIGRAMS + DIVERSITY[:2]


@dataclass
class FeatureData:
    metadata: pd.DataFrame
    fixed: pd.DataFrame
    words: list
    bigrams: list


def entropy(counts):
    total = sum(counts.values())
    return -sum((n/total)*math.log2(n/total) for n in counts.values()) if total else 0.0


def cluster_lengths(phones):
    lengths = []
    run = 0
    for phone in phones + [None]:
        if phone in CONSONANTS:
            run += 1
        else:
            if run >= 2:
                lengths.append(run)
            run = 0
    return lengths


def prepare_dataset(df):
    """Cache fixed features and token counts once, without corpus fitting."""
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f'Missing columns: {sorted(missing)}')
    df = df[REQUIRED].copy()
    for name in ['audio_id', 'speaker_id']:
        if df[name].isna().any() or df[name].astype(str).str.strip().eq('').any():
            raise ValueError(f'Blank {name}')
        df[name] = df[name].astype(str)
    if df.empty or df.audio_id.duplicated().any():
        raise ValueError('Empty dataset or duplicate audio IDs')
    df = df.sort_values('audio_id').reset_index(drop=True)
    df['wer'] = pd.to_numeric(df.wer, errors='raise')
    if not np.isfinite(df.wer).all() or (df.wer < 0).any():
        raise ValueError('WER must be finite and nonnegative')
    values, word_counts, bigram_counts = [], [], []
    for row in df.itertuples(index=False):
        if pd.isna(row.reference_text) or pd.isna(row.word_phonemes):
            raise ValueError(f'Missing transcript or phonemes: {row.audio_id}')
        words = WORD_PATTERN.findall(str(row.reference_text).lower())
        groups = [group.split() for group in str(row.word_phonemes).split('|')]
        n = len(words)
        if (not n or len(groups) != n or any(not group for group in groups)
                or pd.isna(row.unresolved_words) or str(row.unresolved_words).strip()):
            raise ValueError(f'Unresolved or misaligned pronunciation: {row.audio_id}')
        phones = [p for group in groups for p in group]
        pc = Counter(phones)
        if set(pc) - set(PHONEMES):
            raise ValueError(f'Invalid phoneme: {row.audio_id}')
        wc = Counter(sys.intern(w) for w in words)
        bc = Counter(sys.intern(f'{a}_{b}') for group in groups for a, b in zip(group, group[1:]))
        if pd.isna(row.g2p_words):
            raise ValueError(f'Missing fallback metadata: {row.audio_id}')
        fallback = Counter(w.strip().lower() for w in str(row.g2p_words).split(',') if w.strip())
        if fallback - wc:
            raise ValueError(f'Invalid G2P words: {row.audio_id}')
        lengths = [len(w.replace("'", '')) for w in words]
        avg = sum(lengths)/n
        clusters = [c for group in groups for c in cluster_lengths(group)]
        vowels = sum(pc[p] for p in VOWELS)
        total = len(phones)
        values.append([n, avg, max(lengths), math.sqrt(sum((l-avg)**2 for l in lengths)/n),
                       len(wc)/n, sum(fallback.values())/n, total/n, max(map(len, groups)),
                       vowels/n, vowels/total, len(clusters)/n, max(clusters, default=0),
                       *[pc[p]/total for p in PHONEMES], entropy(pc), entropy(bc)])
        word_counts.append(wc)
        bigram_counts.append(bc)
    return FeatureData(df[META].copy(), pd.DataFrame(values, columns=FIXED), word_counts, bigram_counts)


def read_dataset(path):
    return prepare_dataset(pd.read_csv(path, usecols=REQUIRED, keep_default_na=False,
                                       dtype={'audio_id': str, 'speaker_id': str}))


def make_folds(data):
    """Assign every clip to one validation fold, keeping speakers together."""
    groups = data.metadata.speaker_id
    if groups.nunique() < N_FOLDS:
        raise ValueError('At least five speakers are required')
    assignments = np.full(len(groups), -1, dtype=int)
    splitter = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    for fold, (train, val) in enumerate(splitter.split(data.fixed, groups=groups)):
        if set(groups.iloc[train]) & set(groups.iloc[val]):
            raise RuntimeError('Speaker overlap')
        assignments[val] = fold
    if (assignments < 0).any():
        raise RuntimeError('Incomplete fold assignments')
    result = data.metadata[['audio_id', 'speaker_id']].copy()
    result['fold'] = assignments
    return result


def fit_features(data, indices):
    """Learn from explicitly supplied training positions only; never use WER."""
    indices = np.asarray(indices, dtype=int)
    if (indices.ndim != 1 or not len(indices) or len(set(indices)) != len(indices)
            or (indices < 0).any() or (indices >= len(data.fixed)).any()):
        raise ValueError('Invalid fit indices')
    words, bigrams = Counter(), Counter()
    for i in indices:
        words.update(data.words[i])
        bigrams.update(data.bigrams[i])
    # Break equal-frequency ties alphabetically.
    top = sorted(bigrams, key=lambda b: (-bigrams[b], b))[:TOP_BIGRAMS]
    return {'word_counts': dict(words), 'bigram_counts': dict(bigrams),
            'word_total': sum(words.values()), 'bigram_total': sum(bigrams.values()),
            'top_bigrams': top, 'fit_rows': len(indices)}


def feature_columns(state):
    """Explicit predictor allowlists, never including metadata or targets."""
    bigrams = [f'bi_{b}' for b in state['top_bigrams']]
    text = TEXT_FIXED + TEXT_LEARNED
    control = text + COVERAGE
    phonetic = STRUCTURE + UNIGRAMS + bigrams + DIVERSITY
    return {'text': text, 'text_coverage': control, 'phonetic': phonetic,
            'text_structure': control + STRUCTURE, 'text_unigrams': control + UNIGRAMS,
            'text_bigrams': control + bigrams, 'text_diversity_rarity': control + DIVERSITY,
            'text_phonetic': text + phonetic, 'all': control + phonetic}


def transform_features(data, indices, state):
    """Apply training vocabulary and frequency statistics without refitting."""
    indices = np.asarray(indices, dtype=int)
    if indices.ndim != 1 or (indices < 0).any() or (indices >= len(data.fixed)).any():
        raise ValueError('Invalid transform indices')
    words, bigrams = state['word_counts'], state['bigram_counts']
    # Add-one smoothing: one unknown-word bucket and all 39 x 39 phone pairs.
    wd = state['word_total'] + len(words) + 1
    bd = state['bigram_total'] + len(PHONEMES)**2
    wi = {w: math.log2(wd/(c+1)) for w, c in words.items()}
    bi = {b: math.log2(bd/(c+1)) for b, c in bigrams.items()}
    uw, ub = math.log2(wd), math.log2(bd)
    learned = []
    for i in indices:
        wc, bc = data.words[i], data.bigrams[i]
        nw, nb = sum(wc.values()), sum(bc.values())
        learned.append([sum(n*wi.get(w, uw) for w, n in wc.items())/nw,
                        sum(n for w, n in wc.items() if words.get(w, 0) <= RARE_WORD_MAX_COUNT)/nw,
                        *[bc.get(b, 0)/nb if nb else 0.0 for b in state['top_bigrams']],
                        sum(n*bi.get(b, ub) for b, n in bc.items())/nb if nb else 0.0])
    names = TEXT_LEARNED + [f'bi_{b}' for b in state['top_bigrams']] + ['mean_bigram_surprisal']
    X = pd.concat([data.fixed.iloc[indices].reset_index(drop=True),
                   pd.DataFrame(learned, columns=names)], axis=1)
    X = X[feature_columns(state)['all']]
    if not np.isfinite(X.to_numpy()).all():
        raise ValueError('Non-finite predictor')
    return X


def save_json(path, obj):
    with path.open('w') as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def build_development(input_path, output_dir):
    """Prepare and verify development folds without opening test-other."""
    if output_dir.exists():
        raise FileExistsError(f'Use a new output directory: {output_dir}')
    data = read_dataset(input_path)
    assignments = make_folds(data)
    output_dir.mkdir(parents=True)
    assignments.to_csv(output_dir/'fold_assignments.csv', index=False)
    assignments[['speaker_id', 'fold']].drop_duplicates().sort_values('speaker_id').to_csv(
        output_dir/'speaker_folds.csv', index=False)
    summary = []
    for fold in range(N_FOLDS):
        train = np.flatnonzero(assignments.fold.to_numpy() != fold)
        val = np.flatnonzero(assignments.fold.to_numpy() == fold)
        state = fit_features(data, train)
        X_train = transform_features(data, train, state)
        X_val = transform_features(data, val, state)
        if not X_train.columns.equals(X_val.columns):
            raise RuntimeError('Feature schema mismatch')
        save_json(output_dir/f'fold_{fold}_state.json', state)
        summary.append({'fold': fold, 'train_clips': len(train), 'val_clips': len(val),
                        'train_speakers': assignments.iloc[train].speaker_id.nunique(),
                        'val_speakers': assignments.iloc[val].speaker_id.nunique(),
                        'features': X_train.shape[1]})
        print(summary[-1], flush=True)
        del X_train, X_val
    state = fit_features(data, np.arange(len(data.fixed)))
    save_json(output_dir/'full_train_state.json', state)
    save_json(output_dir/'feature_groups.json', feature_columns(state))
    pd.DataFrame(summary).to_csv(output_dir/'fold_summary.csv', index=False)
    print(f'Development checks complete: {len(data.fixed):,} clips, '
          f'{data.metadata.speaker_id.nunique():,} speakers.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT/'data/processed/train-other-500_base.en_processed.csv.gz')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    build_development(args.input, args.output_dir)


if __name__ == '__main__':
    main()
