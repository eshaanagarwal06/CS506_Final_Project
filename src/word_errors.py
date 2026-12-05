"""Word-level study of Whisper errors: which reference words are missed, and why.

Builds a per-word table (one row per reference token with its error status),
adds word-type features (frequency, length, pronunciation, phonetic
neighbourhood, homophones), then runs descriptives, grouped cross-validated
prediction, an interpretable logistic model, and a phone-level study of
substitutions. Figures go to results/figures/words_*, tables and SUMMARY.md to
results/words/.

    python src/word_errors.py --train <raw csv> --output-dir results/words \
        --derived-dir data/derived [--max-speakers N] [--n-jobs 4]
"""
import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '4')

import argparse
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import matplotlib as _mpl
_mpl.rcParams['svg.hashsalt'] = 'cs506'  # stable SVG element ids, so reruns give identical files
import pandas as pd

SRC = Path(__file__).resolve().parent
ROOT = SRC.parent
SEED = 42
N_FOLDS = 5
N_BOOT = 1000
WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")
VOWELS = 'AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split()
CONSONANTS = 'B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH'.split()
PHONEMES = sorted(VOWELS + CONSONANTS)
STATUS_NAMES = ['correct', 'substitution', 'deletion']

# place, manner, voicing for the 24 consonants
CONSONANT_FEATURES = {
    'P': ('bilabial', 'stop', 'vl'), 'B': ('bilabial', 'stop', 'vd'),
    'M': ('bilabial', 'nasal', 'vd'), 'W': ('labial-velar', 'approximant', 'vd'),
    'F': ('labiodental', 'fricative', 'vl'), 'V': ('labiodental', 'fricative', 'vd'),
    'TH': ('dental', 'fricative', 'vl'), 'DH': ('dental', 'fricative', 'vd'),
    'T': ('alveolar', 'stop', 'vl'), 'D': ('alveolar', 'stop', 'vd'),
    'N': ('alveolar', 'nasal', 'vd'), 'S': ('alveolar', 'fricative', 'vl'),
    'Z': ('alveolar', 'fricative', 'vd'), 'L': ('alveolar', 'lateral-approximant', 'vd'),
    'R': ('postalveolar', 'approximant', 'vd'), 'SH': ('postalveolar', 'fricative', 'vl'),
    'ZH': ('postalveolar', 'fricative', 'vd'), 'CH': ('postalveolar', 'affricate', 'vl'),
    'JH': ('postalveolar', 'affricate', 'vd'), 'Y': ('palatal', 'approximant', 'vd'),
    'K': ('velar', 'stop', 'vl'), 'G': ('velar', 'stop', 'vd'),
    'NG': ('velar', 'nasal', 'vd'), 'HH': ('glottal', 'fricative', 'vl'),
}
# Display order: by manner, then place
CONSONANT_ORDER = ['P', 'B', 'T', 'D', 'K', 'G', 'CH', 'JH', 'F', 'V', 'TH', 'DH', 'S', 'Z',
                   'SH', 'ZH', 'HH', 'M', 'N', 'NG', 'W', 'L', 'R', 'Y']
assert sorted(CONSONANT_ORDER) == sorted(CONSONANTS) == sorted(CONSONANT_FEATURES)
OKABE = ['#0072B2', '#E69F00', '#009E73', '#D55E00', '#56B4E9', '#CC79A7', '#F0E442', '#000000']


def say(*args):
    print(time.strftime('%H:%M:%S'), *args, flush=True)


# ----------------------------------------------------------------- loading helpers

def load_normalizer():
    """Whisper's EnglishTextNormalizer, loaded without importing torch when possible."""
    try:
        import importlib.util
        import types
        if 'whisper' not in sys.modules:
            spec = importlib.util.find_spec('whisper')
            stub = types.ModuleType('whisper')
            stub.__path__ = list(spec.submodule_search_locations)
            sys.modules['whisper'] = stub
        from whisper.normalizers import EnglishTextNormalizer
        return EnglishTextNormalizer()
    except Exception:
        sys.modules.pop('whisper', None)
        from whisper.normalizers import EnglishTextNormalizer
        return EnglishTextNormalizer()


def import_pipeline(src_dir=None):
    sys.path.insert(0, str(src_dir or SRC))
    import collect_data
    import preprocess_data
    return collect_data, preprocess_data


# ----------------------------------------------------------------- 1. word table

def align_clip(ref, hyp):
    """Align two normalized strings. Returns (tokens, status codes, hyp words, n_insertions).

    Status codes: 0 correct, 1 substitution, 2 deletion. Insertions are counted only.
    """
    from jiwer import process_words
    ref_tokens = ref.split()
    if not ref_tokens:
        return [], [], [], 0
    result = process_words(ref, hyp)
    tokens = result.references[0]
    hyp_tokens = result.hypotheses[0]
    status = [0] * len(tokens)
    hyp_words = [''] * len(tokens)
    n_ins = 0
    for chunk in result.alignments[0]:
        if chunk.type == 'substitute':
            for k in range(chunk.ref_end_idx - chunk.ref_start_idx):
                status[chunk.ref_start_idx + k] = 1
                hyp_words[chunk.ref_start_idx + k] = hyp_tokens[chunk.hyp_start_idx + k]
        elif chunk.type == 'delete':
            for k in range(chunk.ref_start_idx, chunk.ref_end_idx):
                status[k] = 2
        elif chunk.type == 'insert':
            n_ins += chunk.hyp_end_idx - chunk.hyp_start_idx
    return tokens, status, hyp_words, n_ins


def _align_chunk(src_dir, first_index, rows):
    """Worker: normalize and align a list of (reference, prediction) pairs."""
    sys.path.insert(0, str(src_dir))
    from collect_data import normalize_text
    normalizer = load_normalizer()
    clip_idx, position, n_words, words, status, hyp_words = [], [], [], [], [], []
    clip_stats = []
    for offset, (ref, hyp) in enumerate(rows):
        ref_n = normalize_text(str(ref), normalizer)
        hyp_n = normalize_text('' if hyp is None or (isinstance(hyp, float) and math.isnan(hyp))
                               else str(hyp), normalizer)
        tokens, st, hw, n_ins = align_clip(ref_n, hyp_n)
        index = first_index + offset
        n = len(tokens)
        clip_idx.extend([index] * n)
        position.extend(range(n))
        n_words.extend([n] * n)
        words.extend(tokens)
        status.extend(st)
        hyp_words.extend(hw)
        clip_stats.append((index, n, st.count(1), st.count(2), n_ins))
    return (np.asarray(clip_idx, dtype=np.int32), np.asarray(position, dtype=np.int16),
            np.asarray(n_words, dtype=np.int16), words, np.asarray(status, dtype=np.int8),
            hyp_words, clip_stats)


def build_word_table(df, n_jobs=4, chunk_size=2000):
    """One row per reference token. df needs audio_id, speaker_id, reference_text,
    predicted_text, word_errors and reference_words.

    Returns (words, clips). words has audio_id, speaker_id, position, n_words, word,
    status, error, hyp_word, is_word. clips holds per-clip counts and the sanity check
    against the CSV's own word_errors and reference_words.
    """
    from joblib import Parallel, delayed
    df = df.reset_index(drop=True)
    refs = df['reference_text'].tolist()
    hyps = df['predicted_text'].tolist()
    jobs = []
    for start in range(0, len(df), chunk_size):
        rows = list(zip(refs[start:start + chunk_size], hyps[start:start + chunk_size]))
        jobs.append(delayed(_align_chunk)(str(SRC), start, rows))
    parts = Parallel(n_jobs=n_jobs, backend='loky')(jobs) if n_jobs > 1 else \
        [job[0](*job[1], **job[2]) for job in jobs]
    clip_idx = np.concatenate([p[0] for p in parts])
    position = np.concatenate([p[1] for p in parts])
    n_words = np.concatenate([p[2] for p in parts])
    status = np.concatenate([p[4] for p in parts])
    words = [w for p in parts for w in p[3]]
    hyp_words = [w for p in parts for w in p[5]]
    stats = [s for p in parts for s in p[6]]

    table = pd.DataFrame({
        'audio_id': pd.Categorical.from_codes(clip_idx, categories=df['audio_id'].astype(str)),
        'speaker_id': df['speaker_id'].to_numpy()[clip_idx].astype(np.int32),
        'position': position, 'n_words': n_words,
        'word': pd.Categorical(words),
        'status': pd.Categorical.from_codes(status, categories=STATUS_NAMES),
        'error': (status > 0).astype(np.int8),
        'hyp_word': pd.Categorical(hyp_words),
    })
    cats = table['word'].cat.categories
    ok = np.array([bool(WORD_RE.fullmatch(w)) for w in cats])
    table['is_word'] = ok[table['word'].cat.codes.to_numpy()]

    clips = pd.DataFrame(stats, columns=['clip_index', 'n_ref_tokens', 'n_sub', 'n_del', 'n_ins'])
    clips.insert(0, 'audio_id', df['audio_id'].astype(str).to_numpy())
    clips.insert(1, 'speaker_id', df['speaker_id'].to_numpy())
    clips['csv_reference_words'] = df['reference_words'].to_numpy()
    clips['csv_word_errors'] = df['word_errors'].to_numpy()
    clips['errors_match'] = (clips.n_sub + clips.n_del + clips.n_ins) == clips.csv_word_errors
    clips['words_match'] = clips.n_ref_tokens == clips.csv_reference_words
    return table, clips.drop(columns='clip_index')


# ----------------------------------------------------------------- 2. word-type features

def strip_stress(phones):
    return tuple(re.sub(r'\d', '', p) for p in phones)


def build_lexicon(cmu=None):
    """word -> first pronunciation (stress removed), for alphabetic CMUdict entries."""
    if cmu is None:
        import cmudict
        cmu = cmudict.dict()
    return {w: strip_stress(prons[0]) for w, prons in cmu.items() if WORD_RE.fullmatch(w) and prons}


class NeighbourIndex:
    """Phonetic neighbours at edit distance one, found with wildcard and deletion hashing."""

    def __init__(self, lexicon):
        self.lexicon = lexicon
        self.by_pron = defaultdict(list)
        self.wild = defaultdict(list)
        self.dele = defaultdict(list)
        for word, pron in lexicon.items():
            self.by_pron[pron].append(word)
            for i in range(len(pron)):
                self.wild[pron[:i] + (None,) + pron[i + 1:]].append(word)
            for key in {pron[:i] + pron[i + 1:] for i in range(len(pron))}:
                self.dele[key].append(word)

    def neighbours(self, pron):
        """Distinct lexicon words whose pronunciation is one substitution, insertion or
        deletion away from pron. Words with the identical pronunciation are excluded."""
        pron = tuple(pron)
        if not pron:
            return set()
        found = set()
        for i in range(len(pron)):
            found.update(self.wild.get(pron[:i] + (None,) + pron[i + 1:], ()))
        found.update(self.dele.get(pron, ()))
        for key in {pron[:i] + pron[i + 1:] for i in range(len(pron))}:
            found.update(self.by_pron.get(key, ()))
        found.difference_update(self.by_pron.get(pron, ()))
        return found

    def homophones(self, word, pron):
        """Other lexicon words with exactly this pronunciation."""
        same = self.by_pron.get(tuple(pron), ())
        return len(same) - (1 if word in same else 0)


FIRST_MANNER_OF = {c: v[1].replace('lateral-', '') for c, v in CONSONANT_FEATURES.items()}
MANNERS = ['vowel', 'stop', 'fricative', 'affricate', 'nasal', 'approximant', 'none']


def word_type_features(vocab, index=None, cmu=None, zipf_fn=None):
    """Features computed once per distinct word. Returns a DataFrame indexed by word."""
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    from wordfreq import zipf_frequency
    _, pre = import_pipeline()
    if cmu is None:
        import cmudict
        cmu = cmudict.dict()
    if index is None:
        index = NeighbourIndex(build_lexicon(cmu))
    zipf_fn = zipf_fn or (lambda w: zipf_frequency(w, 'en'))
    lexicon_zipf = {}

    def lex_zipf(w):
        if w not in lexicon_zipf:
            lexicon_zipf[w] = zipf_fn(w)
        return lexicon_zipf[w]

    rows = []
    for word in vocab:
        phones, source = pre.pronounce_word(word)
        z = float(zipf_fn(word))
        neigh = index.neighbours(phones)
        homophones = index.homophones(word, phones)
        variants = len({strip_stress(p) for p in cmu.get(word, ())})
        row = {'word': word, 'zipf': z, 'letters': sum(c.isalpha() for c in word),
               'phones': ' '.join(phones), 'source': source, 'n_phones': len(phones),
               'n_syllables': sum(p in VOWELS for p in phones),
               'in_cmudict': int(source == 'cmudict'), 'n_variants': variants,
               'density': len(neigh),
               'more_frequent_neighbours': sum(lex_zipf(n) > z for n in neigh),
               'homophones': homophones,
               'is_function_word': int(word in ENGLISH_STOP_WORDS)}
        for p in PHONEMES:
            row['ph_' + p] = int(p in phones)
        if not phones:
            row['first_manner'] = 'none'
        elif phones[0] in VOWELS:
            row['first_manner'] = 'vowel'
        else:
            row['first_manner'] = FIRST_MANNER_OF[phones[0]]
        rows.append(row)
    return pd.DataFrame(rows).set_index('word')


def attach_features(table, types=None, **kwargs):
    """Join word-type features and token-context features onto a word table.

    Non-words keep NaN features. Returns (table, types).
    """
    cats = table['word'].cat.categories
    if types is None:
        vocab = [w for w in cats if WORD_RE.fullmatch(w)]
        types = word_type_features(vocab, **kwargs)
    aligned = types.reindex(cats)
    codes = table['word'].cat.codes.to_numpy()
    out = table.copy()
    for col in aligned.columns:
        if col in ('phones', 'source', 'first_manner'):
            cat = pd.Categorical(aligned[col])
            out[col] = pd.Categorical.from_codes(cat.codes[codes], categories=cat.categories)
        else:
            out[col] = aligned[col].to_numpy(dtype=np.float32)[codes]
    n = out['n_words'].to_numpy(dtype=np.float32)
    pos = out['position'].to_numpy(dtype=np.float32)
    out['rel_position'] = np.where(n > 1, pos / np.maximum(n - 1, 1), 0).astype(np.float32)
    out['is_first'] = (out['position'] == 0).astype(np.int8)
    out['is_last'] = (out['position'] == out['n_words'] - 1).astype(np.int8)
    out['log_n_words'] = np.log(n).astype(np.float32)
    return out, types


# ----------------------------------------------------------------- statistics helpers

def wilson(k, n, z=1.96):
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = k / n
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def boot_weights(n_groups, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    weights = np.empty((n_boot, n_groups))
    for b in range(n_boot):
        weights[b] = np.bincount(rng.integers(0, n_groups, n_groups), minlength=n_groups)
    return weights


def cluster_rates(speaker_codes, labels, errors, n_boot=N_BOOT, seed=SEED):
    """Error rate per label with a speaker-cluster bootstrap 95% interval.

    labels: a pandas Categorical or Series (NaN rows are ignored).
    """
    cat = pd.Categorical(labels)
    key = cat.codes.astype(np.int64)
    keep = key >= 0
    n_spk = int(speaker_codes.max()) + 1
    k = len(cat.categories)
    flat = speaker_codes[keep].astype(np.int64) * k + key[keep]
    total = np.bincount(flat, minlength=n_spk * k).reshape(n_spk, k).astype(float)
    wrong = np.bincount(flat, weights=errors[keep], minlength=n_spk * k).reshape(n_spk, k)
    weights = boot_weights(n_spk, n_boot, seed)
    with np.errstate(divide='ignore', invalid='ignore'):
        boot = (weights @ wrong) / (weights @ total)
        rate = wrong.sum(0) / total.sum(0)
    lo, hi = np.nanquantile(boot, [0.025, 0.975], axis=0)
    return pd.DataFrame({'label': cat.categories, 'n': total.sum(0).astype(int),
                         'errors': wrong.sum(0).astype(int), 'rate': rate,
                         'ci_low': lo, 'ci_high': hi})


def paired_loss_delta(speaker_codes, loss_control, loss_extended, n_boot=N_BOOT, seed=SEED):
    """Delta log-loss (control minus extended; positive = extended better) with a
    speaker-cluster bootstrap interval. delta = sum of differences / number of words."""
    n_spk = int(speaker_codes.max()) + 1
    diff = np.bincount(speaker_codes, weights=loss_control - loss_extended, minlength=n_spk)
    count = np.bincount(speaker_codes, minlength=n_spk).astype(float)
    weights = boot_weights(n_spk, n_boot, seed)
    boot = (weights @ diff) / (weights @ count)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return float(diff.sum() / count.sum()), float(lo), float(hi)


# ----------------------------------------------------------------- 6. phone alignment

def align_phones(ref, hyp):
    """Levenshtein alignment of two phone sequences with unit costs.

    Ties are broken deterministically: diagonal (match/substitution) first, then
    deletion, then insertion, tracing back from the end. Returns a list of
    (op, ref_phone, hyp_phone) with op in match, sub, del, ins.
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]),
                          d[i - 1][j] + 1, d[i][j - 1] + 1)
    ops = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append(('match' if ref[i - 1] == hyp[j - 1] else 'sub', ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append(('del', ref[i - 1], ''))
            i -= 1
        else:
            ops.append(('ins', '', hyp[j - 1]))
            j -= 1
    return ops[::-1]


def _property_matrices():
    k = len(CONSONANT_ORDER)
    feats = [CONSONANT_FEATURES[c] for c in CONSONANT_ORDER]
    differ = np.zeros((3, k, k))
    for a in range(k):
        for b in range(k):
            for f in range(3):
                differ[f, a, b] = feats[a][f] != feats[b][f]
    place, manner, voice = differ
    ones = np.ones((k, k))
    off = 1 - np.eye(k)
    n_diff = place + manner + voice
    props = {
        'keep_manner': (ones - manner) * off,
        'keep_place': (ones - place) * off,
        'keep_voicing': (ones - voice) * off,
        'differ_only_manner': (manner * (1 - place) * (1 - voice)) * off,
        'differ_only_place': (place * (1 - manner) * (1 - voice)) * off,
        'differ_only_voicing': (voice * (1 - place) * (1 - manner)) * off,
        'differ_in_exactly_one': (n_diff == 1).astype(float) * off,
    }
    return props


PROPERTY_MATRICES = _property_matrices()


def similarity_from_matrix(counts):
    """counts: (B, 24, 24) consonant->consonant substitution counts in CONSONANT_ORDER
    (reference on rows). Returns {property: (observed, chance)} arrays of length B.

    Chance for one event with reference r is sum over h != r of q(h)/(1-q(r)) times the
    indicator that the property holds, with q the marginal distribution of hypothesis
    consonants over all events; averaged over events.
    """
    counts = np.asarray(counts, dtype=float)
    total = counts.sum((1, 2))
    n_ref = counts.sum(2)
    with np.errstate(divide='ignore', invalid='ignore'):
        q = counts.sum(1) / total[:, None]
        out = {}
        for name, prop in PROPERTY_MATRICES.items():
            observed = (counts * prop).sum((1, 2)) / total
            expected_r = np.einsum('rh,bh->br', prop, q) / (1 - q)
            expected_r = np.where(1 - q > 1e-12, expected_r, 0.0)
            out[name] = (observed, (n_ref * expected_r).sum(1) / total)
    return out


def similarity_vs_chance(pair_counts):
    """pair_counts: {(ref_consonant, hyp_consonant): count}. Returns {property: (obs, chance)}."""
    index = {c: i for i, c in enumerate(CONSONANT_ORDER)}
    m = np.zeros((1, len(index), len(index)))
    for (r, h), c in pair_counts.items():
        if r != h:
            m[0, index[r], index[h]] += c
    return {k: (float(v[0][0]), float(v[1][0])) for k, v in similarity_from_matrix(m).items()}


# ----------------------------------------------------------------- figures

def _save(fig, name, fig_dir):
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ('png', 'svg'):
        fig.savefig(fig_dir / f'{name}.{ext}', dpi=150, bbox_inches='tight',
                    metadata={'Date': None} if ext == 'svg' else None)
    import matplotlib.pyplot as plt
    plt.close(fig)


def _style():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
                         'axes.prop_cycle': matplotlib.cycler(color=OKABE)})
    return plt


def fig_frequency(freq, fig_dir, overall):
    import chart_style as cs
    fig, ax = cs.canvas(8.2, 5.4, left=0.55, right=1.25, top=1.15, bottom=1.25)
    main = freq[freq.label != 'OOV'].copy()
    x = main.lo.to_numpy() + 0.25                      # middle of each half-step band
    rate = main.rate.to_numpy() * 100
    ax.fill_between(x, main.ci_low * 100, main.ci_high * 100, color=cs.BLUE_LIGHT, lw=0, alpha=0.6, zorder=2)
    ax.plot(x, rate, color=cs.BLUE, lw=2.2, zorder=3)
    ax.scatter(x, rate, s=16, color=cs.BLUE, zorder=4)
    top = 85
    oov = freq[freq.label == 'OOV']
    if len(oov):
        o = oov.iloc[0]
        ax.plot([0.35, 0.35], [o.ci_low * 100, o.ci_high * 100], color=cs.INK, lw=1)
        ax.scatter([0.35], [o.rate * 100], s=34, color=cs.INK, zorder=4)
        ax.text(0.55, o.rate * 100, f'Not in the word list at all\n(mostly names): {o.rate:.0%}',
                color=cs.INK, fontsize=9, va='center')
        ax.axvline(0.85, color=cs.GRID, lw=0.8)
    if len(main):
        ax.text(x[0] + 0.18, rate[0] + 1, f'{rate[0]:.0f}%', color=cs.BLUE, fontsize=9.5, fontweight='bold', va='bottom')
        ax.text(x[-1] + 0.12, rate[-1], f'{rate[-1]:.1f}%', color=cs.BLUE, fontsize=9.5, fontweight='bold', va='center')
    ax.axhline(overall * 100, color=cs.TEXT, lw=0.9, ls=(0, (4, 3)), zorder=1)
    ax.text(8.15, overall * 100, f'All words: {overall:.1%}', fontsize=9, color=cs.TEXT, va='center')
    # everyday examples placed on the line (Zipf values from wordfreq)
    examples = [('scullery', 2.2), ('lantern', 3.6), ('window', 4.8), ('said', 6.0), ('the', 7.7)]
    for word, z in examples:
        if len(main) >= 2 and x.min() <= z <= x.max():
            yv = float(np.interp(z, x, rate))
            ax.annotate(f'"{word}"', (z, yv), xytext=(z + 0.08, yv + (9 if yv > 12 else 15)), fontsize=8.5, color=cs.TEXT,
                        style='italic', arrowprops=dict(arrowstyle='-', color=cs.MUTED, lw=0.6))
    ax.set_ylim(0, top)
    ax.set_yticks(range(0, 81, 20))
    ax.set_yticklabels([f'{t}%' for t in range(0, 81, 20)])
    ticks = [1, 2, 3, 4, 5, 6, 7, 8]
    names = ['1 in\n100m', '1 in\n10m', '1 in\n1m', '1 in\n100,000', '1 in\n10,000', '1 in\n1,000', '1 in\n100', '1 in\n10']
    ax.set_xticks(ticks)
    ax.set_xticklabels(names, fontsize=8.5)
    ax.set_xlim(0.1, 8.1)
    cs.grid(ax, 'y')
    ax.axhline(0, color=cs.BASELINE, lw=1)
    ax.text(0, -0.2, 'How often the word turns up in everyday English  →  more common',
            transform=ax.transAxes, fontsize=8.5, color=cs.MUTED)
    cs.header(fig, 'The rarer the word, the more often Whisper gets it wrong',
              'Share of words Whisper transcribed wrongly, by how common the word is')
    cs.footer(fig, f'Source: {int(freq.n.sum()):,} words in LibriSpeech train-other-500, transcribed by Whisper base.en. '
                   'Word frequency from the wordfreq list (Zipf scale,\nwhere each step is ten times more common). '
                   'Shading: 95% intervals from resampling speakers; most are thinner than the line.')
    cs.save(fig, fig_dir / 'words_error_vs_frequency')
def fig_density(dens, fig_dir):
    plt = _style()
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    bands = list(dict.fromkeys(dens.freq_band))
    labels = list(dict.fromkeys(dens.density_band))
    plotted = 0
    for i, band in enumerate(bands):
        sub = dens[dens.freq_band == band].set_index('density_band').reindex(labels).dropna(subset=['rate'])
        sub = sub[sub.n >= 500]
        plotted += len(sub)
        xs = [labels.index(v) for v in sub.index]
        ax.errorbar(xs, sub.rate * 100, yerr=[(sub.rate - sub.ci_low) * 100,
                                              (sub.ci_high - sub.rate) * 100],
                    fmt='o-', capsize=2, color=OKABE[i % len(OKABE)], label=f'frequency {band}')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    if plotted:  # small runs may have no cell of 500 words; a log axis cannot be empty
        ax.set_yscale('log')
    ax.set_xlabel('phonetic neighbours (other words one sound away)')
    ax.set_ylabel('words misrecognised (%)')
    rising = 0
    total = 0
    for band in bands:
        sub = dens[(dens.freq_band == band) & (dens.n >= 500)]
        if len(sub) >= 2:
            total += 1
            rising += int(sub.iloc[-1].rate > sub.iloc[0].rate)
    ax.set_title('At fixed frequency, words with more neighbours are missed more often' if total and rising == total
                 else f'Neighbour count and errors at fixed frequency: rises in {rising} of {total} bands')
    if plotted:
        ax.legend(frameon=False, fontsize=8, title='Zipf band', title_fontsize=8)
    _save(fig, 'words_density_within_frequency', fig_dir)


def fig_categories(cat, fig_dir):
    plt = _style()
    groups = list(dict.fromkeys(cat.category))
    fig, axes = plt.subplots(1, len(groups), figsize=(3.2 * len(groups), 3.8), sharey=True)
    for ax, g in zip(axes, groups):
        sub = cat[cat.category == g]
        ax.bar(range(len(sub)), sub.rate * 100, color=OKABE[0],
               yerr=[(sub.rate - sub.ci_low) * 100, (sub.ci_high - sub.rate) * 100], capsize=3)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub.level, rotation=45, ha='right', fontsize=8)
        ax.set_title(g.replace('_', ' '), fontsize=9)
    axes[0].set_ylabel('words misrecognised (%)')
    fig.suptitle('Word error rate by category (95% speaker-cluster CI)', fontweight='bold', y=1.02)
    _save(fig, 'words_categories', fig_dir)


def fig_model_deltas(deltas, fig_dir):
    plt = _style()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    if 'grouping' not in deltas:
        deltas = deltas.assign(grouping='speaker')
    comps = list(dict.fromkeys(deltas.comparison))
    series = [(m, g) for g in ('speaker', 'word_type') for m in ('boosting', 'logistic')
              if ((deltas.model == m) & (deltas.grouping == g)).any()]
    glabel = {'speaker': 'speaker-grouped folds', 'word_type': 'word-type-grouped folds (unseen words)'}
    for j, (model, grouping) in enumerate(series):
        sub = deltas[(deltas.model == model) & (deltas.grouping == grouping)].set_index('comparison').reindex(comps)
        y = np.arange(len(comps)) + (j - (len(series) - 1) / 2) * 0.18
        ax.errorbar(sub.delta_log_loss, y, xerr=[sub.delta_log_loss - sub.ci_low, sub.ci_high - sub.delta_log_loss],
                    fmt='o' if grouping == 'speaker' else 's', mfc=OKABE[0 if model == 'boosting' else 1] if grouping == 'speaker' else 'white',
                    capsize=3, color=OKABE[0 if model == 'boosting' else 1], label=f'{model}, {glabel[grouping]}')
    ax.axvline(0, color='black', lw=0.8)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels(comps)
    ax.invert_yaxis()
    ax.set_xlabel('improvement in log-loss (nats per word; positive = extended model better)')

    def pick(g, comp):
        r = deltas[(deltas.model == 'boosting') & (deltas.grouping == g) & (deltas.comparison == comp)]
        return r.iloc[0] if len(r) else None
    parts = []
    for g, name in (('speaker', 'seen words'), ('word_type', 'unseen words')):
        c, sd = pick(g, 'L -> L+C'), pick(g, 'L+C -> L+C+S')
        if c is not None:
            parts.append(f'{name}: C {100 * c.relative_to_control:.1f}%, S {100 * sd.relative_to_control:.1f}%')
    ax.set_title('Boosting log-loss gain from confusability (C) and sound identity (S)\n' + '; '.join(parts), fontsize=10)
    ax.legend(frameon=False, fontsize=7)
    _save(fig, 'words_model_comparison', fig_dir)


FOREST_GROUPS = [
    ('How common and how long the word is', [
        ('zipf', 'More common word'),
        ('letters', 'Longer word (more letters)'),
        ('in_cmudict', 'Word is in the pronunciation dictionary'),
        ('is_function_word', 'Small grammar word ("the", "of", "and")')]),
    ('Where the word sits', [
        ('rel_position', 'Later in the sentence'),
        ('is_first', 'First word of the sentence'),
        ('is_last', 'Last word of the sentence'),
        ('log_n_words', 'Longer sentence')]),
    ('How easily it sounds like other words', [
        ('log_density', 'More words that sound almost the same'),
        ('log_more_frequent_neighbours', '...that are more common than it'),
        ('homophone_flag', 'Has a homophone ("knight" and "night")'),
        ('log_homophones', 'Number of homophones'),
        ('n_variants', 'More than one accepted pronunciation')]),
]


def fig_forest(odds, fig_dir):
    import chart_style as cs
    rows = odds.set_index('term')
    present = [(g, [(t, l) for t, l in items if t in rows.index]) for g, items in FOREST_GROUPS]
    present = [(g, items) for g, items in present if items]
    n_rows = sum(len(items) for _, items in present) + len(present)
    fig, ax = cs.canvas(8.2, 0.33 * n_rows + 2.3, left=3.2, right=0.4, top=1.25, bottom=1.0)
    lo_all, hi_all = rows.ci_low.min(), rows.ci_high.max()
    y = 0
    for heading, items in present:
        ax.text(-0.02, y, heading.upper(), transform=ax.get_yaxis_transform(), ha='right', fontsize=8,
                fontweight='bold', color=cs.MUTED, va='center')
        y -= 1
        for term, label in items:
            r = rows.loc[term]
            clear = r.ci_low > 1 or r.ci_high < 1
            colour = (cs.RED if r.odds_ratio > 1 else cs.BLUE) if clear else cs.CONTEXT
            ax.plot([r.ci_low, r.ci_high], [y, y], color=colour, lw=2.2, solid_capstyle='round', zorder=2)
            ax.scatter([r.odds_ratio], [y], s=38, color=colour if clear else cs.MUTED, zorder=3,
                       edgecolor='white', linewidth=0.8)
            ax.text(-0.02, y, label, transform=ax.get_yaxis_transform(), ha='right', va='center',
                    fontsize=9.5, color=cs.INK)
            y -= 1
    ax.axvline(1, color=cs.TEXT, lw=1, zorder=1)
    ax.set_xscale('log')
    from matplotlib.ticker import FixedLocator, NullLocator
    ticks = [t for t in (0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3) if lo_all * 0.85 <= t <= hi_all * 1.2]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticklabels([f'×{t:g}' for t in ticks])
    ax.set_xlim(lo_all * 0.85, hi_all * 1.2)
    ax.set_ylim(y + 0.4, 0.6)
    ax.set_yticks([])
    cs.grid(ax, 'x')
    ax.text(1.04, 1.0, 'more likely to be wrong →', transform=ax.get_xaxis_transform(), ha='left',
            va='bottom', fontsize=8.5, color=cs.RED)
    ax.text(0.96, 1.0, '← less likely', transform=ax.get_xaxis_transform(), ha='right', va='bottom',
            fontsize=8.5, color=cs.BLUE)
    cs.header(fig, 'How common a word is matters far more than how it sounds',
              'How each trait changes the odds that Whisper gets a word wrong, with the other traits held equal',
              'Grey: the effect could be zero. Dot = best estimate, line = 95% range.')
    cs.footer(fig, 'Source: every word in LibriSpeech train-other-500, Whisper base.en. Logistic regression with all traits '
                   'together. Measured traits are compared one\nstandard deviation apart (a typical gap between words); '
                   'yes/no traits compare yes with no. Intervals allow for repeated speakers and repeated words.')
    cs.save(fig, fig_dir / 'words_odds_ratios')
def fig_heatmap(matrix, fig_dir):
    plt = _style()
    norm = matrix / np.maximum(matrix.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(norm, cmap='viridis')
    ax.set_xticks(range(len(CONSONANT_ORDER)))
    ax.set_xticklabels(CONSONANT_ORDER, fontsize=8)
    ax.set_yticks(range(len(CONSONANT_ORDER)))
    ax.set_yticklabels(CONSONANT_ORDER, fontsize=8)
    ax.set_xlabel('consonant Whisper wrote (hypothesis)')
    ax.set_ylabel('consonant in the reference')
    ax.set_title('Consonant substitutions concentrate on similar sounds (rows sum to 1)')
    fig.colorbar(im, ax=ax, fraction=0.04, label='share of substitutions of that reference consonant')
    _save(fig, 'words_consonant_confusions', fig_dir)


def fig_same_sound(dist, fig_dir):
    plt = _style()
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    x = np.arange(len(dist))
    ax.bar(x, dist.share * 100, color=[OKABE[2], OKABE[0], OKABE[1]],
           yerr=[(dist.share - dist.ci_low) * 100, (dist.ci_high - dist.share) * 100], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels([c.replace(' ', chr(10), 1) for c in dist.category], fontsize=8)
    ax.set_ylabel('word substitutions (%)')
    ax.set_title(f'{100 * dist.share.iloc[0]:.0f}% of substitutions sound identical to the reference word '
                 '(spelling or homophone), '
                 f'{100 * dist.share.iloc[1]:.0f}% differ by one phone', fontsize=9)
    _save(fig, 'words_same_sound_substitutions', fig_dir)


SIMILARITY_ROWS = [
    ('How often the swapped-in consonant keeps...', [
        ('keep_manner', 'the same air release', 'p → k'),
        ('keep_place', 'the same place in the mouth', 'p → m'),
        ('keep_voicing', 'the voice buzz on or off as before', 'p → s')]),
    ('How often it changes only...', [
        ('differ_only_manner', 'the air release', 't → s'),
        ('differ_only_place', 'the place in the mouth', 'p → t'),
        ('differ_only_voicing', 'the voice buzz', 'p → b')]),
    ('', [('differ_in_exactly_one', 'Changes exactly one of the three', '')]),
]


def fig_similarity(sim, fig_dir):
    import chart_style as cs
    s = sim.set_index('property')
    groups = [(g, [r for r in rows if r[0] in s.index]) for g, rows in SIMILARITY_ROWS]
    groups = [(g, rows) for g, rows in groups if rows]
    n_rows = sum(len(r) for _, r in groups) + sum(1 for g, _ in groups if g)
    fig, ax = cs.canvas(8.2, 0.42 * n_rows + 2.9, left=3.3, right=0.6, top=1.55, bottom=1.05)
    y = 0
    first = True
    for heading, rows in groups:
        if heading:
            ax.text(-0.02, y, heading.upper(), transform=ax.get_yaxis_transform(), ha='right', va='center',
                    fontsize=8, fontweight='bold', color=cs.MUTED)
            y -= 1
        for prop, label, example in rows:
            r = s.loc[prop]
            obs, ch = r.observed * 100, r.chance * 100
            highlight = prop == 'differ_only_voicing'
            colour = cs.RED if highlight else cs.BLUE
            ax.plot([ch, obs], [y, y], color=cs.GRID if not highlight else cs.RED_LIGHT, lw=3, zorder=1,
                    solid_capstyle='butt')
            ax.scatter([ch], [y], s=46, facecolor='white', edgecolor=cs.MUTED, linewidth=1.3, zorder=2)
            ax.scatter([obs], [y], s=52, color=colour, zorder=3)
            ax.plot([r.obs_ci_low * 100, r.obs_ci_high * 100], [y, y], color=cs.INK, lw=0.8, zorder=4)
            ax.plot([r.chance_ci_low * 100, r.chance_ci_high * 100], [y, y], color=cs.INK, lw=0.8, zorder=4)
            ax.text(-0.02, y, label + (f'   {example}' if example else ''), transform=ax.get_yaxis_transform(),
                    ha='right', va='center', fontsize=9.5, color=cs.INK)
            right = obs > ch
            ax.text(obs + (1.2 if right else -1.2), y, f'{obs:.0f}%', ha='left' if right else 'right', va='center',
                    fontsize=9, fontweight='bold', color=colour)
            if first:
                ax.annotate('Whisper', (obs, y), xytext=(obs, y + 0.62), ha='center', fontsize=8.5, color=cs.BLUE)
                ax.annotate('if swaps were random', (ch, y), xytext=(ch, y + 0.62), ha='center', fontsize=8.5,
                            color=cs.MUTED)
                first = False
            if abs(obs - ch) < 1:
                ax.text(obs - 5.8, y, 'same as random', ha='right', va='center', fontsize=8.5, color=cs.MUTED)
            if highlight and ch > 0:
                ax.text(obs + 5, y, f'{obs / ch:.0f} times the random rate', va='center', fontsize=8.5, color=cs.RED)
            y -= 1
        y -= 0.3
    ax.set_xlim(0, 55)
    ax.set_ylim(y + 0.5, 1.0)
    ax.set_yticks([])
    ax.set_xticks(range(0, 51, 10))
    ax.set_xticklabels([f'{t}%' for t in range(0, 51, 10)])
    cs.grid(ax, 'x')
    n = int(s.n_events.iloc[0]) if 'n_events' in s else 0
    cs.header(fig, 'When Whisper mishears a consonant, it usually picks a close relative',
              'Share of consonant swaps with each property, compared with what random swaps would give',
              'Every consonant has three traits: where in the mouth it is made (lips, teeth, throat), how the air\n'
              'comes out (a pop like p, a hiss like s, a hum like m), and whether the voice buzzes (b) or not (p).')
    cs.footer(fig, f'Source: {n:,} consonant swaps by Whisper base.en in LibriSpeech train-other-500, from aligned pronunciations. '
                   'Random rate: swaps drawn\nfrom the same mix of consonants. Black lines on the dots: 95% intervals '
                   'from resampling speakers (most are too narrow to see).')
    cs.save(fig, fig_dir / 'words_similarity_vs_chance')
CONFUSABILITY_TERMS = {'log_density', 'log_more_frequent_neighbours', 'homophone_flag',
                       'log_homophones', 'n_variants'}

# ----------------------------------------------------------------- feature groups

L_FEATURES = ['zipf', 'letters', 'in_cmudict', 'is_function_word', 'rel_position',
              'is_first', 'is_last', 'log_n_words']
C_FEATURES = ['log_density', 'log_more_frequent_neighbours', 'homophone_flag',
              'log_homophones', 'n_variants']
S_FEATURES = ['n_phones', 'n_syllables'] + ['ph_' + p for p in PHONEMES] + \
    ['manner_' + m for m in MANNERS]
FEATURE_LABELS = {
    'zipf': 'word frequency (Zipf)', 'letters': 'letters', 'in_cmudict': 'in pronunciation dictionary',
    'is_function_word': 'stop word', 'rel_position': 'position in sentence (0 to 1)',
    'is_first': 'first word', 'is_last': 'last word', 'log_n_words': 'log sentence length',
    'log_density': 'log(1 + neighbours)', 'log_more_frequent_neighbours': 'log(1 + more frequent neighbours)',
    'homophone_flag': 'has a homophone', 'log_homophones': 'log(1 + homophones)',
    'n_variants': 'pronunciation variants', 'n_phones': 'phones', 'n_syllables': 'syllables',
}


def design_frame(words):
    """Model features for non-number words (rows of `words` with is_word true)."""
    w = words
    f = pd.DataFrame(index=w.index)
    f['zipf'] = w['zipf'].astype(np.float32)
    f['letters'] = w['letters'].astype(np.float32)
    f['in_cmudict'] = w['in_cmudict'].astype(np.float32)
    f['is_function_word'] = w['is_function_word'].astype(np.float32)
    f['rel_position'] = w['rel_position'].astype(np.float32)
    f['is_first'] = w['is_first'].astype(np.float32)
    f['is_last'] = w['is_last'].astype(np.float32)
    f['log_n_words'] = w['log_n_words'].astype(np.float32)
    f['log_density'] = np.log1p(w['density']).astype(np.float32)
    f['log_more_frequent_neighbours'] = np.log1p(w['more_frequent_neighbours']).astype(np.float32)
    f['homophone_flag'] = (w['homophones'] > 0).astype(np.float32)
    f['log_homophones'] = np.log1p(w['homophones']).astype(np.float32)
    f['n_variants'] = w['n_variants'].astype(np.float32)
    f['n_phones'] = w['n_phones'].astype(np.float32)
    f['n_syllables'] = w['n_syllables'].astype(np.float32)
    for p in PHONEMES:
        f['ph_' + p] = w['ph_' + p].astype(np.float32)
    manner = w['first_manner'].astype(str)
    for m in MANNERS:
        f['manner_' + m] = (manner == m).astype(np.float32)
    return f


# ----------------------------------------------------------------- 4. prediction

def cross_validated_models(X, y, speakers, n_jobs=4):
    """Pooled out-of-fold predictions for every config and model."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits

    configs = {'L': L_FEATURES, 'L+C': L_FEATURES + C_FEATURES, 'L+S': L_FEATURES + S_FEATURES,
               'L+C+S': L_FEATURES + C_FEATURES + S_FEATURES,
               # extra (not in the brief): length in phones only, to separate length from sound identity
               'L+P': L_FEATURES + ['n_phones', 'n_syllables']}
    makers = {
        'logistic': lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)),
        'boosting': lambda: HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.1, max_leaf_nodes=31, early_stopping=False, random_state=SEED),
    }
    folds = list(GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(X, y, speakers))
    oof = {(m, c): np.zeros(len(y), dtype=np.float64) for m in makers for c in configs}
    with threadpool_limits(limits=n_jobs):
        for cname, cols in configs.items():
            data = X[cols].to_numpy(dtype=np.float32)
            for fold, (train, test) in enumerate(folds):
                for mname, make in makers.items():
                    t0 = time.time()
                    model = make().fit(data[train], y[train])
                    oof[(mname, cname)][test] = model.predict_proba(data[test])[:, 1]
                    say(f'  {cname:6s} fold {fold + 1}/{N_FOLDS} {mname:8s} {time.time() - t0:6.0f}s')
            del data
    return oof, configs


def evaluate_models(oof, y, speakers):
    from sklearn.metrics import brier_score_loss, roc_auc_score
    eps = 1e-15
    base = float(y.mean())
    base_loss = float(-(base * np.log(base) + (1 - base) * np.log(1 - base)))
    losses, rows = {}, []
    for (model, cfg), p in oof.items():
        p = np.clip(p, eps, 1 - eps)
        loss = -(y * np.log(p) + (1 - y) * np.log(1 - p))
        losses[(model, cfg)] = loss
        rows.append({'model': model, 'config': cfg, 'log_loss': float(loss.mean()),
                     'auc': float(roc_auc_score(y, p)), 'brier': float(brier_score_loss(y, p)),
                     'base_rate_log_loss': base_loss, 'n_words': len(y), 'error_rate': base})
    metrics = pd.DataFrame(rows)
    comparisons = [('L', 'L+C'), ('L', 'L+S'), ('L+C', 'L+C+S'), ('L+S', 'L+C+S'), ('L+P', 'L+S')]
    drows = []
    for model in sorted({m for m, _ in oof}):
        for a, b in comparisons:
            delta, lo, hi = paired_loss_delta(speakers, losses[(model, a)], losses[(model, b)])
            drows.append({'model': model,
                          'comparison': f'{a} -> {b}' + (' (extra)' if a == 'L+P' else ''), 'delta_log_loss': delta,
                          'ci_low': lo, 'ci_high': hi,
                          'relative_to_control': delta / float(losses[(model, a)].mean())})
    return metrics, pd.DataFrame(drows)


# ----------------------------------------------------------------- 5. interpretable model

def fit_logit(X, y, speakers, terms, standardize, word_types=None):
    """Logit with standard errors clustered by speaker, or by speaker and word type (two-way)
    when word_types is given. Word properties are fixed per word type and each type repeats
    many times, so speaker-only clustering understates their uncertainty.

    If both homophone terms are present, adds a row 'one_homophone_combined': the odds ratio
    for a word with exactly one homophone against none (flag plus count term, delta method)."""
    import statsmodels.api as sm
    Z = X[terms].astype(np.float64).copy()
    scale = {}
    for t in standardize:
        scale[t] = (Z[t].mean(), Z[t].std())
        Z[t] = (Z[t] - scale[t][0]) / scale[t][1]
    model = sm.Logit(y, sm.add_constant(Z.to_numpy()))
    groups = np.asarray(speakers) if word_types is None else np.column_stack([speakers, word_types])
    res = model.fit(disp=0, maxiter=100, cov_type='cluster', cov_kwds={'groups': groups})
    names = ['const'] + terms
    ci = np.asarray(res.conf_int())
    rows = []
    for i, name in enumerate(names):
        rows.append({'term': name, 'label': FEATURE_LABELS.get(name, name),
                     'unit': 'per 1 SD' if name in standardize else ('flag' if name != 'const' else ''),
                     'sd': scale[name][1] if name in scale else np.nan,
                     'coef': res.params[i], 'odds_ratio': float(np.exp(res.params[i])),
                     'ci_low': float(np.exp(ci[i, 0])), 'ci_high': float(np.exp(ci[i, 1])),
                     'p_value': float(res.pvalues[i])})
    if 'homophone_flag' in terms and 'log_homophones' in terms:
        from scipy.stats import norm
        c = np.zeros(len(names))
        c[names.index('homophone_flag')] = 1.0
        k = names.index('log_homophones')
        c[k] = np.log(2) / scale['log_homophones'][1] if 'log_homophones' in scale else np.log(2)
        est = float(c @ np.asarray(res.params))
        se = float(np.sqrt(c @ np.asarray(res.cov_params()) @ c))
        rows.append({'term': 'one_homophone_combined', 'label': 'one homophone (flag and count combined)',
                     'unit': 'one vs none', 'sd': np.nan, 'coef': est, 'odds_ratio': float(np.exp(est)),
                     'ci_low': float(np.exp(est - 1.96 * se)), 'ci_high': float(np.exp(est + 1.96 * se)),
                     'p_value': float(2 * norm.sf(abs(est / se)))})
    return pd.DataFrame(rows), int(len(y))


# ----------------------------------------------------------------- 6. sound confusions

def sound_confusions(words, n_boot=N_BOOT):
    """Phone-level analysis of word substitutions. Returns (long counts, sim table, shares,
    consonant matrix, info)."""
    _, pre = import_pipeline()
    sub = words[(words.status == 'substitution') & words.is_word].copy()
    sub['hyp_word'] = sub['hyp_word'].astype(str)
    sub = sub[sub.hyp_word.map(lambda w: bool(WORD_RE.fullmatch(w)))]
    sub['word'] = sub['word'].astype(str)
    all_ids = np.sort(words['speaker_id'].unique())
    sub['spk'] = np.searchsorted(all_ids, sub['speaker_id'].to_numpy())
    n_spk = len(all_ids)
    pairs = sub.groupby(['spk', 'word', 'hyp_word'], observed=True).size().reset_index(name='count')
    say(f'  {len(sub):,} alphabetic substitutions, {pairs[["word", "hyp_word"]].drop_duplicates().shape[0]:,} distinct pairs')

    pron_cache = {}

    def pron(w):
        if w not in pron_cache:
            pron_cache[w] = pre.pronounce_word(w)
        return pron_cache[w]

    index = {c: i for i, c in enumerate(CONSONANT_ORDER)}
    k = len(index)
    ops_cache = {}
    long_counts = Counter()
    per_speaker = np.zeros((n_spk, k * k))
    kind_counts = Counter()
    dist_by_speaker = np.zeros((n_spk, 3))
    same_pairs = Counter()
    used = 0
    for spk, w, h, count in pairs.itertuples(index=False):
        key = (w, h)
        if key not in ops_cache:
            (pw, sw), (ph, sh) = pron(w), pron(h)
            ok = sw != 'unresolved' and sh != 'unresolved' and pw and ph
            ops_cache[key] = align_phones(pw, ph) if ok else None
        ops = ops_cache[key]
        if ops is None:
            continue
        used += count
        distance = sum(op != 'match' for op, _, _ in ops)
        dist_by_speaker[spk, min(distance, 2)] += count
        if distance == 0:
            same_pairs[key] += count
        for op, r, hy in ops:
            long_counts[(op, r, hy)] += count
            if op == 'sub':
                rc, hc = r in index, hy in index
                kind_counts[('consonant' if rc else 'vowel') + '->' + ('consonant' if hc else 'vowel')] += count
                if rc and hc:
                    per_speaker[spk, index[r] * k + index[hy]] += count
    long = pd.DataFrame([{'op': o, 'ref_phone': r, 'hyp_phone': h, 'count': c}
                         for (o, r, h), c in sorted(long_counts.items())])

    total = per_speaker.sum(0).reshape(1, k, k)
    observed = similarity_from_matrix(total)
    weights = boot_weights(n_spk, n_boot)
    boot_counts = (weights @ per_speaker).reshape(n_boot, k, k)
    boot = similarity_from_matrix(boot_counts)
    rows = []
    for name in PROPERTY_MATRICES:
        o, c = observed[name][0][0], observed[name][1][0]
        bo, bc = boot[name]
        rows.append({'property': name, 'observed': o, 'chance': c, 'difference': o - c,
                     'obs_ci_low': np.nanquantile(bo, 0.025), 'obs_ci_high': np.nanquantile(bo, 0.975),
                     'chance_ci_low': np.nanquantile(bc, 0.025), 'chance_ci_high': np.nanquantile(bc, 0.975),
                     'diff_ci_low': np.nanquantile(bo - bc, 0.025), 'diff_ci_high': np.nanquantile(bo - bc, 0.975),
                     'n_events': int(total.sum())})
    sim = pd.DataFrame(rows)
    n_sub_events = sum(kind_counts.values())
    shares = pd.DataFrame([{'kind': kd, 'count': c, 'share': c / n_sub_events}
                           for kd, c in sorted(kind_counts.items())])
    dist_labels = ['identical pronunciation', 'one phone differs', 'two or more phones differ']
    dist_total = dist_by_speaker.sum(0)
    boot_d = (weights @ dist_by_speaker)
    boot_share = boot_d / boot_d.sum(1, keepdims=True)
    dist = pd.DataFrame({'category': dist_labels, 'count': dist_total.astype(int),
                         'share': dist_total / dist_total.sum(),
                         'ci_low': np.quantile(boot_share, 0.025, axis=0),
                         'ci_high': np.quantile(boot_share, 0.975, axis=0)})
    same = pd.DataFrame([{'ref_word': w, 'hyp_word': h, 'count': c,
                          'pronunciation': ' '.join(pron(w)[0])} for (w, h), c in same_pairs.most_common(30)])
    info = {'alphabetic_substitution_tokens': int(len(sub)), 'tokens_aligned': int(used),
            'phone_substitution_events': int(n_sub_events)}
    return long, sim, shares, total[0], info, dist, same


# ----------------------------------------------------------------- descriptives

def descriptives(words, out_dir, fig_dir):
    """Tables 3a-3f. words: non-number rows with features. Returns a dict of results."""
    res = {}
    spk = pd.Categorical(words['speaker_id']).codes.astype(np.int64)
    err = words['error'].to_numpy(dtype=np.float64)
    overall = float(err.mean())
    res['overall'] = overall

    # error by frequency band
    z = words['zipf'].to_numpy()
    lo = np.where(z > 0, np.floor(np.clip(z, 1.0, 7.9) * 2) / 2, np.nan)
    band = pd.Series(np.where(z > 0, [f'{v:.1f}' for v in lo], 'OOV'))
    order = [f'{v:.1f}' for v in np.arange(1.0, 8.0, 0.5)] + ['OOV']
    band = pd.Categorical(band, categories=[o for o in order if (band == o).any()])
    freq = cluster_rates(spk, band, err)
    freq['lo'] = [float(l) if l != 'OOV' else np.nan for l in freq.label]
    freq['band'] = [f'{float(l):.1f}-{float(l) + 0.5:.1f}' if l != 'OOV' else 'OOV' for l in freq.label]
    freq = freq[['band', 'label', 'lo', 'n', 'errors', 'rate', 'ci_low', 'ci_high']]
    freq.to_csv(out_dir / 'error_by_frequency.csv', index=False)
    fig_frequency(freq, fig_dir, overall)
    res['freq'] = freq

    # density within frequency bands
    has = (words['n_phones'] > 0) & (z > 0)
    fb = pd.cut(z, [0, 3, 4, 5, 6, 9], labels=['<3', '3-4', '4-5', '5-6', '>=6'], right=False)
    db = pd.cut(words['density'].to_numpy(), [-1, 0, 2, 5, 10, 20, 1e9],
                labels=['0', '1-2', '3-5', '6-10', '11-20', '21+'])
    combo = pd.Series(fb.astype(str) + '|' + db.astype(str))
    combo[~has.to_numpy()] = np.nan
    cats = [f'{f}|{d}' for f in fb.categories for d in db.categories]
    dens = cluster_rates(spk, pd.Categorical(combo, categories=cats), err)
    dens['freq_band'] = dens.label.str.split('|').str[0]
    dens['density_band'] = dens.label.str.split('|').str[1]
    dens = dens[['freq_band', 'density_band', 'n', 'errors', 'rate', 'ci_low', 'ci_high']]
    dens.to_csv(out_dir / 'error_by_density_within_frequency.csv', index=False)
    fig_density(dens, fig_dir)
    res['dens'] = dens

    # categories
    frames = []
    letters = pd.cut(words['letters'].to_numpy(), [0, 2, 3, 4, 5, 6, 7, 8, 9, 100],
                     labels=['1-2', '3', '4', '5', '6', '7', '8', '9', '10+'])
    specs = {
        'dictionary_source': pd.Categorical(np.where(words['in_cmudict'] == 1, 'in dictionary', 'g2p guess'),
                                            categories=['in dictionary', 'g2p guess']),
        'word_class': pd.Categorical(np.where(words['is_function_word'] == 1, 'stop word', 'other word'),
                                     categories=['stop word', 'other word']),
        'homophone': pd.Categorical(np.where(words['homophones'] > 0, 'has homophone', 'no homophone'),
                                    categories=['has homophone', 'no homophone']),
        'letters': letters,
    }
    for name, labels in specs.items():
        r = cluster_rates(spk, labels, err)
        r.insert(0, 'category', name)
        frames.append(r.rename(columns={'label': 'level'}))
    cat = pd.concat(frames, ignore_index=True)
    cat.to_csv(out_dir / 'error_by_category.csv', index=False)
    fig_categories(cat, fig_dir)
    res['cat'] = cat

    # top words, substitution pairs, deletion-prone words (Wilson intervals)
    w = words[['word', 'status', 'hyp_word']].copy()
    w['word'] = w['word'].astype(str)
    w['hyp_word'] = w['hyp_word'].astype(str)
    ct = pd.crosstab(w['word'], w['status'])
    base = pd.DataFrame({'n': ct.sum(1), 'substitutions': ct.get('substitution', 0), 'deletions': ct.get('deletion', 0)})
    base['errors'] = base.substitutions + base.deletions
    base['rate'] = base.errors / base.n
    base['ci_low'], base['ci_high'] = wilson(base.errors, base.n)
    subs = w[w.status == 'substitution']
    pair_counts = subs.groupby(['word', 'hyp_word']).size().rename('count').reset_index()
    top_sub = pair_counts.sort_values(['word', 'count', 'hyp_word'], ascending=[True, False, True]) \
        .drop_duplicates('word').set_index('word')
    big = base[base.n >= 200].copy()
    big['top_substitution'] = top_sub['hyp_word'].reindex(big.index)
    big['top_substitution_count'] = top_sub['count'].reindex(big.index).astype('Int64')
    top_words = big.sort_values('rate', ascending=False).head(30).reset_index()
    top_words.to_csv(out_dir / 'top30_error_words.csv', index=False)
    res['top_words'] = top_words
    pairs = pair_counts.sort_values('count', ascending=False).head(30).copy()
    pairs['word_occurrences'] = base['n'].reindex(pairs.word).to_numpy()
    pairs['share_of_word_occurrences'] = pairs['count'] / pairs.word_occurrences
    pairs.rename(columns={'word': 'ref_word', 'hyp_word': 'hyp_word'}).to_csv(
        out_dir / 'top30_substitution_pairs.csv', index=False)
    res['top_pairs'] = pairs
    big['deletion_rate'] = big.deletions / big.n
    big['del_ci_low'], big['del_ci_high'] = wilson(big.deletions, big.n)
    dele = big.sort_values('deletion_rate', ascending=False).head(20).reset_index()
    dele[['word', 'n', 'deletions', 'deletion_rate', 'del_ci_low', 'del_ci_high']].to_csv(
        out_dir / 'top20_deleted_words.csv', index=False)
    res['top_deleted'] = dele
    res['n_types'] = int(len(base))
    return res


# ----------------------------------------------------------------- summary

def fmt_ci(v, lo, hi, digits=4):
    return f'{v:.{digits}f} (95% CI {lo:.{digits}f} to {hi:.{digits}f})'


def findings(ctx):
    d = ctx['desc']
    odds = ctx['odds'].set_index('term')
    deltas = ctx['deltas'][ctx['deltas'].grouping == 'speaker'].set_index(['model', 'comparison'])
    out = []
    freq = d['freq']
    top = freq[(freq.label != 'OOV') & (freq.lo >= 6)]
    bottom = freq[(freq.label != 'OOV') & (freq.lo < 3)]
    out.append(f"- Frequency is the dominant factor: the rate falls from {100 * bottom.errors.sum() / bottom.n.sum():.1f}% "
               f"for words rarer than Zipf 3 to {100 * top.errors.sum() / top.n.sum():.1f}% for words at Zipf 6 or above.")

    def excl(term):
        r = odds.loc[term]
        return r.ci_low > 1 or r.ci_high < 1, r

    parts = []
    for term, name in [('log_density', 'neighbour count'), ('log_more_frequent_neighbours', 'more frequent neighbours'),
                       ('homophone_flag', 'having a homophone')]:
        hit, r = excl(term)
        parts.append(f"{name} OR {r.odds_ratio:.2f} ({r.ci_low:.2f} to {r.ci_high:.2f}, "
                     + ('interval excludes 1' if hit else 'interval includes 1') + ')')
    dens = d['dens']
    rising = total = 0
    for band in dens.freq_band.unique():
        sub = dens[(dens.freq_band == band) & (dens.n >= 500)]
        if len(sub) >= 2:
            total += 1
            rising += int(sub.iloc[-1].rate > sub.iloc[0].rate)
    out.append(f'- Raw error rates are higher in the top neighbour band than the bottom one in {rising} of {total} frequency bands, '
               'but with frequency, letters, dictionary status, stop-word status and position controlled the logit gives: '
               + '; '.join(parts) + '.')
    for g, name in (('speaker', 'speaker-grouped folds'), ('word_type', 'word-type-grouped folds, unseen words')):
        if (('boosting', 'L -> L+C') not in deltas.index) or g not in set(ctx['deltas'].grouping):
            continue
        dg = ctx['deltas'][ctx['deltas'].grouping == g].set_index(['model', 'comparison'])
        c, sd = dg.loc[('boosting', 'L -> L+C')], dg.loc[('boosting', 'L+C -> L+C+S')]
        ls = dg.loc[('boosting', 'L+P -> L+S (extra)')]
        cs = dg.loc[('boosting', 'L+S -> L+C+S')] if ('boosting', 'L+S -> L+C+S') in dg.index else None
        out.append(f"- Prediction, boosting, {name}: confusability features lower held-out log-loss by "
                   f"{100 * c.relative_to_control:.1f}% (gain {c.delta_log_loss:.4f}, CI {c.ci_low:.4f} to {c.ci_high:.4f}); "
                   f"sound identity adds a further {100 * sd.relative_to_control:.1f}% (CI {sd.ci_low:.4f} to {sd.ci_high:.4f}); "
                   f"sound identity beyond phone count (L+P -> L+S) {100 * ls.relative_to_control:.1f}%"
                   + (f"; confusability beyond sound identity (L+S -> L+C+S) {100 * cs.relative_to_control:.1f}% "
                      f"(CI {cs.ci_low:.4f} to {cs.ci_high:.4f})" if cs is not None else '') + '.')
    sim = ctx['sim'].set_index('property')
    out.append(f"- Consonant substitutions keep manner {100 * sim.loc['keep_manner'].observed:.0f}% of the time "
               f"(chance {100 * sim.loc['keep_manner'].chance:.0f}%) and place {100 * sim.loc['keep_place'].observed:.0f}% "
               f"(chance {100 * sim.loc['keep_place'].chance:.0f}%); voicing is kept {100 * sim.loc['keep_voicing'].observed:.0f}% "
               f"(chance {100 * sim.loc['keep_voicing'].chance:.0f}%), and "
               f"{100 * sim.loc['differ_only_voicing'].observed:.0f}% differ in voicing alone (chance {100 * sim.loc['differ_only_voicing'].chance:.0f}%).")
    out.append('- Some of the highest-error words may be spelling or transcription conventions rather than acoustic '
               'mistakes; check top30_error_words.csv and top30_same_sound_substitutions.csv before reading them as hard words.')
    return out


def write_summary(path, ctx):
    d, r = ctx['desc'], ctx['run']
    freq, dens = d['freq'], d['dens']
    lines = ['# Word-level errors: Whisper base.en on LibriSpeech train-other-500', '']
    lines += ['## Main findings', ''] + findings(ctx) + ['']
    lines += ['## Scope', '',
              f"- Data: {r['n_clips']:,} clips from {r['n_speakers']:,} speakers"
              + (f" (quick mode: {r['max_speakers']} speakers)" if r['max_speakers'] else ' (all speakers)') + '.',
              f"- {r['n_tokens']:,} reference tokens after Whisper's English normalization; "
              f"{r['n_nonword']:,} ({100 * r['n_nonword'] / r['n_tokens']:.1f}%) are not alphabetic words "
              '(mostly numbers, because the normalizer turns spelled numbers into digits) and are excluded '
              f"from every analysis below. {r['n_words']:,} word tokens ({d['n_types']:,} word types) remain.",
              f"- Sanity check against the CSV: {r['mismatch_errors']} clips where substitutions + deletions + "
              f"insertions differ from word_errors, {r['mismatch_words']} clips where the reference token count "
              f"differs from reference_words, out of {r['n_clips']:,}."
              + (f" Reasons: {r['mismatch_note']}" if r['mismatch_errors'] or r['mismatch_words'] else ''),
              f"- Words whose pronunciation could not be found at all: {r['n_unresolved']:,}. "
              f"Words that needed a g2p guess (not in CMUdict): {r['n_g2p_tokens']:,} tokens "
              f"({100 * r['n_g2p_tokens'] / r['n_words']:.1f}% of words, {r['n_g2p_types']:,} types).", '']
    low = freq[(freq.label != 'OOV') & (freq.lo >= 1)]
    hi_band = low[low.lo >= 6.0]
    lo_band = low[low.lo < 3.0]
    oov = freq[freq.label == 'OOV']
    hi_rate = hi_band.errors.sum() / hi_band.n.sum()
    lo_rate = lo_band.errors.sum() / lo_band.n.sum()
    lines += ['## Frequency', '',
              f"- Overall word error rate (substitutions + deletions per reference word, non-number words): "
              f"{100 * d['overall']:.2f}%.",
              f"- Words with Zipf frequency 6 or higher (the commonest words) are missed {100 * hi_rate:.2f}% of the time; "
              f"words below Zipf 3 (rarer than one per million) {100 * lo_rate:.1f}%, a ratio of about {lo_rate / hi_rate:.0f} to 1.",
              ]
    if len(oov):
        o = oov.iloc[0]
        lines.append(f"- Words absent from the frequency list (mostly names and archaic forms): {100 * o.rate:.1f}% "
                     f"({o.n:,} tokens).")
    lines += ['']
    # density
    fixed = []
    for band in dens.freq_band.unique():
        sub = dens[(dens.freq_band == band) & (dens.n >= 500)]
        if len(sub) >= 2:
            fixed.append(f"{band}: {100 * sub.iloc[0].rate:.1f}% ({sub.iloc[0].density_band} neighbours) vs "
                         f"{100 * sub.iloc[-1].rate:.1f}% ({sub.iloc[-1].density_band})")
    lines += ['## Neighbours and homophones', '',
              '- Error rate at the lowest vs highest neighbour band within each frequency band (bands with at least 500 words): '
              + '; '.join(fixed) + '.']
    lo_or = ctx['odds'].set_index('term')
    for term, text in [('log_density', 'neighbour count (per 1 SD of log(1+neighbours))'),
                       ('log_more_frequent_neighbours', 'more frequent neighbours (per 1 SD)'),
                       ('homophone_flag', 'having a homophone'),
                       ('log_homophones', 'number of homophones (per 1 SD of log(1+homophones))'),
                       ('n_variants', 'pronunciation variants (per 1 SD)')]:
        row = lo_or.loc[term]
        lines.append(f"- Logit odds ratio, {text}: {row.odds_ratio:.3f} (95% CI {row.ci_low:.3f} to {row.ci_high:.3f}).")
    lines.append(f"- Logit fitted on {ctx['logit_n']:,} sampled words with frequency, length, dictionary status, "
                 'stop-word status and position controlled; intervals are cluster-robust by speaker and word type (two-way). '
                 'Neighbour count and length are strongly related, so see the robustness model in '
                 'logit_robust_odds_ratios.csv, which adds phones and syllables.')
    rob = ctx['odds_robust'].set_index('term')
    lines.append('- Robustness model odds ratios: ' + '; '.join(
        f"{t} {rob.loc[t].odds_ratio:.3f} ({rob.loc[t].ci_low:.3f} to {rob.loc[t].ci_high:.3f})"
        for t in ['log_density', 'log_more_frequent_neighbours', 'homophone_flag']) + '.')
    lines.append('')
    # prediction
    m, dl = ctx['metrics'], ctx['deltas']
    lines += ['## Prediction (5-fold CV, pooled out-of-fold)', '',
              'Two groupings: folds grouped by speaker (validation speakers unseen, words seen) and folds grouped by '
              'word type (validation words unseen, so a model cannot memorise per-word error rates). '
              'Bootstrap clusters are speakers and word types respectively (1,000 resamples).']
    for g, title in (('speaker', 'Speaker-grouped'), ('word_type', 'Word-type-grouped')):
        mg, dg = m[m.grouping == g], dl[dl.grouping == g]
        if mg.empty:
            continue
        lines += ['', f'### {title}', '',
                  f"- Modelled on {int(mg.n_words.iloc[0]):,} words"
                  + (f" from {ctx['cv_speakers']} speakers (subsample of whole speakers)"
                     if g == 'speaker' and ctx['cv_subsampled'] else ' (all)')
                  + f"; base-rate log-loss {mg.base_rate_log_loss.iloc[0]:.4f}."]
        for model in mg.model.unique():
            s_ = mg[mg.model == model].set_index('config')
            lines.append(f"- {model}: log-loss " + ', '.join(f"{c} {s_.loc[c].log_loss:.4f}" for c in s_.index)
                         + '; AUC ' + ', '.join(f"{c} {s_.loc[c].auc:.3f}" for c in s_.index) + '.')
        lines.append('- Improvement in log-loss (positive = extended model better):')
        for row in dg.itertuples():
            verdict = 'interval excludes 0' if row.ci_low > 0 or row.ci_high < 0 else 'interval includes 0'
            lines.append(f"  - {row.model}, {row.comparison}: {fmt_ci(row.delta_log_loss, row.ci_low, row.ci_high, 5)} "
                         f"({100 * row.relative_to_control:.2f}% of control loss; {verdict}).")
    lines.append('')
    # confusions
    sim = ctx['sim'].set_index('property')
    sh = ctx['shares'].set_index('kind')
    lines += ['## Sound confusions in substitutions', '',
              f"- {ctx['sound_info']['tokens_aligned']:,} word substitutions with pronunciations on both sides "
              f"gave {ctx['sound_info']['phone_substitution_events']:,} phone substitutions after Levenshtein alignment "
              f"({ctx['n_cc']:,} consonant-to-consonant).",
              '- Phone substitution kinds: ' + ', '.join(f"{k} {100 * v:.1f}%" for k, v in sh.share.items()) + '.',
              '- Consonant substitutions that keep a property, observed vs chance (95% CI of the difference):']
    for name, row in sim.iterrows():
        lines.append(f"  - {name}: {100 * row.observed:.1f}% vs {100 * row.chance:.1f}% "
                     f"(difference {100 * row.difference:+.1f} points, {100 * row.diff_ci_low:+.1f} to {100 * row.diff_ci_high:+.1f}).")
    dist = ctx['dist'].set_index('category')
    lines.append('- Distance between reference and hypothesis pronunciations over all substitutions with both pronunciations '
                 '(first CMUdict pronunciation or g2p; speaker-cluster 95% CI): ' + '; '.join(
                     f"{k} {100 * r.share:.1f}% ({100 * r.ci_low:.1f} to {100 * r.ci_high:.1f})" for k, r in dist.iterrows())
                 + '. Identical pronunciation means phonetically right but written differently (homophones, spelling variants).'
                 + ' Most common: ' + ', '.join(f"{r['ref_word']}/{r['hyp_word']}" for r in ctx['same'].head(6).to_dict('records')) + '.')
    tw = d['top_words'].head(8)
    lines += ['', '## Words and pairs', '',
              '- Highest error rates among words with at least 200 occurrences: '
              + '; '.join(f"{x['word']} {100 * x['rate']:.0f}% (n={x['n']:,}, mostly -> {x['top_substitution']})" for x in tw.to_dict('records')) + '.',
              '- Most frequent substitutions: ' + '; '.join(
                  f"{x['word']} -> {x['hyp_word']} ({x['count']:,})" for x in d['top_pairs'].head(8).to_dict('records')) + '.',
              '- Most deletion-prone words: ' + '; '.join(
                  f"{x['word']} {100 * x['deletion_rate']:.1f}%" for x in d['top_deleted'].head(8).to_dict('records')) + '.', '']
    lines += ['## Method notes and limits', '',
              "- Insertions cannot be tied to a reference word; they are counted per clip only, and words are scored "
              'against the normalized reference, so some "errors" are spelling or number-format differences that survive normalization.',
              '- Word frequency comes from wordfreq (external text), not from LibriSpeech. Neighbours are searched in CMUdict '
              '(first pronunciation, stress removed); out-of-dictionary words use g2p pronunciations against the same lexicon. '
              'Neighbour counts of rare names are therefore noisy.',
              '- Intervals: speaker-cluster bootstrap (1,000 resamples) for rates, model deltas and consonant-similarity shares; '
              'Wilson intervals for the per-word tables; two-way (speaker and word type) cluster-robust standard errors for the logit.',
              '- Read-aloud audiobook speech only; one model (base.en). Associations are not causes: neighbour count and word '
              'length are strongly related, and frequency is linear in the logit, so some nonlinearity can leak into the '
              'confusability terms. The boosting comparison guards against that.',
              '', '## Run', '',
              f"- Command: `{r['command']}`", f"- Run time: {r['minutes']:.1f} minutes (wall clock) for the speaker-grouped analysis."]
    if 'type_cv_minutes' in r:
        lines.append(f"- Word-type-grouped CV: {r['type_cv_minutes']:.1f} minutes.")
    lines.append('')
    Path(path).write_text('\n'.join(lines), encoding='utf-8')


# ----------------------------------------------------------------- driver

def select_speakers(df, max_speakers):
    speakers = np.array(sorted(df['speaker_id'].unique()))
    if max_speakers and max_speakers < len(speakers):
        rng = np.random.default_rng(SEED)
        keep = np.sort(rng.choice(speakers, size=max_speakers, replace=False))
        return df[df['speaker_id'].isin(keep)].reset_index(drop=True)
    return df.reset_index(drop=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', required=True, help='raw results CSV')
    ap.add_argument('--output-dir', default='results/words')
    ap.add_argument('--derived-dir', default='data/derived')
    ap.add_argument('--max-speakers', type=int, default=None)
    ap.add_argument('--n-jobs', type=int, default=4)
    ap.add_argument('--cv-speakers', type=int, default=None,
                    help='subsample this many whole speakers for the cross-validated models')
    ap.add_argument('--reuse-table', action='store_true', help='reuse a saved word table if present')
    ap.add_argument('--reuse-models', action='store_true',
                    help='reload saved model_metrics.csv/model_deltas.csv for groupings already present')
    ap.add_argument('--skip-models', action='store_true', help='development only')
    args = ap.parse_args(argv)
    t_start = time.time()
    n_jobs = min(args.n_jobs, 4)
    out_dir = (ROOT / args.output_dir) if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    derived = (ROOT / args.derived_dir) if not Path(args.derived_dir).is_absolute() else Path(args.derived_dir)
    fig_dir = out_dir.parent / 'figures'
    if out_dir.name != 'words':
        fig_dir = out_dir / 'figures'
    out_dir.mkdir(parents=True, exist_ok=True)
    derived.mkdir(parents=True, exist_ok=True)
    command = 'python src/word_errors.py ' + ' '.join(argv if argv is not None else sys.argv[1:])

    raw = pd.read_csv(args.train, usecols=['audio_id', 'speaker_id', 'reference_text', 'predicted_text',
                                           'reference_words', 'word_errors'])
    raw = select_speakers(raw, args.max_speakers)
    stem = Path(args.train).stem
    tag = f'{stem}_{args.max_speakers}spk' if args.max_speakers else stem
    table_path, clips_path = derived / f'words_{tag}.parquet', derived / f'clips_{tag}.parquet'
    say(f'{len(raw):,} clips, {raw.speaker_id.nunique():,} speakers')

    if args.reuse_table and table_path.exists():
        words = pd.read_parquet(table_path)
        clips = pd.read_parquet(clips_path)
        say('reused word table')
    else:
        say('aligning ...')
        table, clips = build_word_table(raw, n_jobs=n_jobs)
        say(f'{len(table):,} reference tokens; computing word-type features ...')
        words, types = attach_features(table)
        words.to_parquet(table_path, index=False)
        clips.to_parquet(clips_path, index=False)
        types.to_csv(derived / f'word_types_{tag}.csv')
        say('saved word table')

    # sanity checks
    mism_e, mism_w = int((~clips.errors_match).sum()), int((~clips.words_match).sum())
    note = ''
    if mism_e or mism_w:
        bad = clips[~(clips.errors_match & clips.words_match)]
        note = (f"{len(bad)} clips differ; first few: " + ', '.join(bad.audio_id.head(5)) + '.')
    n_tokens = len(words)
    nonword = int((~words.is_word).sum())
    wd = words[words.is_word].reset_index(drop=True)
    wd['word'] = wd['word'].cat.remove_unused_categories()
    n_unres = int((wd['n_phones'] == 0).sum())
    run = {'n_clips': len(clips), 'n_speakers': int(clips.speaker_id.nunique()),
           'max_speakers': args.max_speakers, 'n_tokens': n_tokens, 'n_nonword': nonword,
           'n_words': len(wd), 'mismatch_errors': mism_e, 'mismatch_words': mism_w, 'mismatch_note': note,
           'n_unresolved': n_unres, 'n_g2p_tokens': int((wd.in_cmudict == 0).sum()),
           'n_g2p_types': int(wd.loc[wd.in_cmudict == 0, 'word'].nunique()), 'command': command}
    say(f"sanity: {mism_e} error-count mismatches, {mism_w} word-count mismatches; "
        f"{nonword:,} non-word tokens of {n_tokens:,}")

    ctx = {'run': run}
    say('descriptives ...')
    ctx['desc'] = descriptives(wd, out_dir, fig_dir)

    say('sound confusions ...')
    long, sim, shares, cmat, info, dist, same = sound_confusions(wd)
    long.to_csv(out_dir / 'phone_confusion_counts.csv', index=False)
    sim.to_csv(out_dir / 'consonant_similarity_vs_chance.csv', index=False)
    shares.to_csv(out_dir / 'phone_substitution_kinds.csv', index=False)
    pd.DataFrame(cmat, index=CONSONANT_ORDER, columns=CONSONANT_ORDER).to_csv(
        out_dir / 'consonant_confusion_matrix.csv')
    dist.to_csv(out_dir / 'substitution_pronunciation_distance.csv', index=False)
    same.to_csv(out_dir / 'top30_same_sound_substitutions.csv', index=False)
    fig_same_sound(dist, fig_dir)
    fig_heatmap(cmat, fig_dir)
    fig_similarity(sim, fig_dir)
    ctx.update(dist=dist, same=same, sim=sim, shares=shares, sound_info=info, n_cc=int(cmat.sum()))

    say('design matrices ...')
    X = design_frame(wd)
    y = wd['error'].to_numpy(dtype=np.float64)
    spk_all = pd.Categorical(wd['speaker_id']).codes.astype(np.int64)
    type_all = pd.Categorical(wd['word']).codes.astype(np.int64)

    say('interpretable logit ...')
    rng = np.random.default_rng(SEED)
    take = np.sort(rng.choice(len(wd), size=min(1_000_000, len(wd)), replace=False))
    std_terms = ['zipf', 'letters', 'rel_position', 'log_n_words', 'log_density',
                 'log_more_frequent_neighbours', 'log_homophones', 'n_variants']
    terms = L_FEATURES + C_FEATURES
    odds, n_logit = fit_logit(X.iloc[take], y[take], spk_all[take], terms, std_terms, type_all[take])
    odds.to_csv(out_dir / 'logit_odds_ratios.csv', index=False)
    rterms = terms + ['n_phones', 'n_syllables']
    odds_r, _ = fit_logit(X.iloc[take], y[take], spk_all[take], rterms, std_terms + ['n_phones', 'n_syllables'],
                          type_all[take])
    odds_r.to_csv(out_dir / 'logit_robust_odds_ratios.csv', index=False)
    fig_forest(odds, fig_dir)
    ctx.update(odds=odds, odds_robust=odds_r, logit_n=n_logit)

    if args.skip_models:
        say('models skipped')
        metrics = deltas = None
    else:
        mpath, dpath = out_dir / 'model_metrics.csv', out_dir / 'model_deltas.csv'
        metrics = deltas = None
        if args.reuse_models and mpath.exists():
            metrics, deltas = pd.read_csv(mpath), pd.read_csv(dpath)
            for frame in (metrics, deltas):
                if 'grouping' not in frame:
                    frame.insert(0, 'grouping', 'speaker')
            info = json.loads((out_dir / 'run_info.json').read_text(encoding='utf-8'))
            run.update({k: info[k] for k in ('command', 'minutes', 'model_minutes', 'cv_subsampled', 'cv_speakers',
                                             'type_cv_minutes') if k in info})
            run.setdefault('cv_subsampled', False)
            run.setdefault('cv_speakers', run['n_speakers'])
            say('reused saved speaker-grouped model results')
        else:
            t_models = time.time()
            spk_ids = np.unique(wd['speaker_id'])
            cv_sub = bool(args.cv_speakers and args.cv_speakers < len(spk_ids))
            if cv_sub:
                keep = np.random.default_rng(SEED).choice(spk_ids, size=args.cv_speakers, replace=False)
                mask = wd['speaker_id'].isin(keep).to_numpy()
            else:
                mask = np.ones(len(wd), dtype=bool)
            Xm, ym = X[mask].reset_index(drop=True), y[mask]
            sm_codes = pd.Categorical(wd['speaker_id'][mask]).codes.astype(np.int64)
            say(f'speaker-grouped CV on {mask.sum():,} words, {sm_codes.max() + 1} speakers ...')
            oof, _ = cross_validated_models(Xm, ym, sm_codes, n_jobs=n_jobs)
            metrics, deltas = evaluate_models(oof, ym, sm_codes)
            metrics.insert(0, 'grouping', 'speaker')
            deltas.insert(0, 'grouping', 'speaker')
            run['cv_subsampled'], run['cv_speakers'] = cv_sub, int(sm_codes.max() + 1)
            run['model_minutes'] = (time.time() - t_models) / 60
            del oof, Xm
        if not (args.reuse_models and 'word_type' in set(metrics.grouping)):
            t_type = time.time()
            metrics = metrics[metrics.grouping != 'word_type']
            deltas = deltas[deltas.grouping != 'word_type']
            type_codes = pd.Categorical(wd['word']).codes.astype(np.int64)
            say(f'word-type-grouped CV on {len(y):,} words, {type_codes.max() + 1:,} word types ...')
            oof_t, _ = cross_validated_models(X, y, type_codes, n_jobs=n_jobs)
            m2, d2 = evaluate_models(oof_t, y, type_codes)
            m2.insert(0, 'grouping', 'word_type')
            d2.insert(0, 'grouping', 'word_type')
            metrics, deltas = pd.concat([metrics, m2], ignore_index=True), pd.concat([deltas, d2], ignore_index=True)
            run['type_cv_minutes'] = (time.time() - t_type) / 60
        metrics.to_csv(mpath, index=False)
        deltas.to_csv(dpath, index=False)
        fig_model_deltas(deltas, fig_dir)
        ctx.update(metrics=metrics, deltas=deltas, cv_subsampled=run['cv_subsampled'],
                   cv_speakers=run['cv_speakers'])

    if 'minutes' not in run:
        run['minutes'] = (time.time() - t_start) / 60
    (out_dir / 'run_info.json').write_text(json.dumps(run, indent=2, default=str), encoding='utf-8')
    if metrics is not None:
        write_summary(out_dir / 'SUMMARY.md', ctx)
    say(f'done in {run["minutes"]:.1f} minutes')


if __name__ == '__main__':
    main()
