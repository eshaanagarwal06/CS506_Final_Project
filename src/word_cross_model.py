"""Word-level comparison of Whisper tiny.en, base.en and small.en on test-other.

    python src/word_cross_model.py --release-dir <dir with test-other_{model}_results.csv> \
        --output-dir results/cross_model --figures-dir results/figures [--n-jobs 4]

Uses the word-table builder and feature code from word_errors.py. All three models
transcribed the same 2,939 clips, so reference tokens line up one to one.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib as _mpl
_mpl.rcParams['svg.hashsalt'] = 'cs506'  # stable SVG element ids, so reruns give identical files
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import word_errors as we

MODELS = ['tiny.en', 'base.en', 'small.en']
COLORS = {'tiny.en': we.OKABE[3], 'base.en': we.OKABE[0], 'small.en': we.OKABE[2]}


def load_tables(release_dir, n_jobs):
    tables, sanity = {}, []
    for model in MODELS:
        path = Path(release_dir) / f'test-other_{model}_results.csv'
        df = pd.read_csv(path, usecols=['audio_id', 'speaker_id', 'reference_text', 'predicted_text',
                                        'reference_words', 'word_errors'])
        table, clips = we.build_word_table(df, n_jobs=n_jobs)
        tables[model] = table
        sanity.append({'model': model, 'clips': len(clips), 'speakers': int(clips.speaker_id.nunique()),
                       'tokens': len(table), 'error_count_mismatches': int((~clips.errors_match).sum()),
                       'word_count_mismatches': int((~clips.words_match).sum())})
    vocab = sorted({w for t in tables.values() for w in t['word'].cat.categories if we.WORD_RE.fullmatch(w)})
    types = we.word_type_features(vocab)
    words = {m: we.attach_features(t, types=types)[0] for m, t in tables.items()}
    return words, pd.DataFrame(sanity)


def check_aligned(words):
    ref = words[MODELS[0]]
    for m in MODELS[1:]:
        o = words[m]
        same = (len(o) == len(ref) and (o['audio_id'].astype(str).to_numpy() == ref['audio_id'].astype(str).to_numpy()).all()
                and (o['position'].to_numpy() == ref['position'].to_numpy()).all()
                and (o['word'].astype(str).to_numpy() == ref['word'].astype(str).to_numpy()).all())
        if not same:
            raise SystemExit(f'Reference tokens of {m} do not line up with {MODELS[0]}')


def cond_prob(a, b, spk, weights):
    """P(b | a) with a speaker-cluster bootstrap interval."""
    n_spk = int(spk.max()) + 1
    num = np.bincount(spk, weights=(a & b).astype(float), minlength=n_spk)
    den = np.bincount(spk, weights=a.astype(float), minlength=n_spk)
    boot = (weights @ num) / (weights @ den)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return num.sum() / den.sum(), lo, hi


def fig_frequency(freq, fig_dir):
    plt = we._style()
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    for m in MODELS:
        sub = freq[(freq.model == m) & (freq.label != 'OOV')]
        ax.errorbar(sub.lo + (MODELS.index(m) - 1) * 0.06, sub.rate * 100,
                    yerr=[(sub.rate - sub.ci_low) * 100, (sub.ci_high - sub.rate) * 100],
                    fmt='o-', capsize=2, color=COLORS[m], label=m)
    ax.set_yscale('log')
    ax.set_xlabel('word frequency (Zipf scale, lower edge of one-unit band; 3 = 1 per million words)')
    ax.set_ylabel('words misrecognised (%)')
    ax.set_title('All three models fail on rare words; larger models fail less at every frequency')
    ax.legend(frameon=False)
    we._save(fig, 'words_cross_model_frequency', fig_dir)


def fig_odds(odds, fig_dir):
    plt = we._style()
    terms = [t for t in odds.term.unique() if t not in ('const', 'one_homophone_combined')]
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(terms) + 1.6))
    for j, m in enumerate(MODELS):
        sub = odds[odds.model == m].set_index('term').reindex(terms)
        y = np.arange(len(terms)) + (j - 1) * 0.22
        ax.hlines(y, sub.ci_low, sub.ci_high, color=COLORS[m])
        ax.scatter(sub.odds_ratio, y, color=COLORS[m], zorder=3, label=m, s=18)
    ax.axvline(1, color='black', lw=0.8)
    ax.set_xscale('log')
    ax.set_yticks(range(len(terms)))
    ax.set_yticklabels([we.FEATURE_LABELS.get(t, t) for t in terms])
    ax.invert_yaxis()
    ax.set_xlabel('odds ratio of a word error (per 1 SD, or flag); 95% CI, clustered by speaker (33) and word type')
    ax.set_title('Same word properties predict errors in all three models')
    ax.legend(frameon=False, fontsize=8)
    we._save(fig, 'words_cross_model_odds', fig_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--release-dir', required=True)
    ap.add_argument('--output-dir', default='results/cross_model')
    ap.add_argument('--figures-dir', default='results/figures')
    ap.add_argument('--n-jobs', type=int, default=4)
    args = ap.parse_args(argv)
    t0 = time.time()
    out = Path(args.output_dir)
    out = out if out.is_absolute() else we.ROOT / out
    fig_dir = Path(args.figures_dir)
    fig_dir = fig_dir if fig_dir.is_absolute() else we.ROOT / fig_dir
    out.mkdir(parents=True, exist_ok=True)
    command = 'python src/word_cross_model.py ' + ' '.join(argv if argv is not None else sys.argv[1:])

    we.say('building word tables ...')
    words, sanity = load_tables(args.release_dir, min(args.n_jobs, 4))
    check_aligned(words)
    sanity.to_csv(out / 'sanity_check.csv', index=False)
    keep = words[MODELS[0]]['is_word'].to_numpy()
    n_tokens, n_nonword = len(keep), int((~keep).sum())
    wd = {m: w[keep].reset_index(drop=True) for m, w in words.items()}
    ref = wd[MODELS[0]]
    spk = pd.Categorical(ref['speaker_id']).codes.astype(np.int64)
    n_spk = int(spk.max()) + 1
    weights = we.boot_weights(n_spk)
    wrong = {m: wd[m]['error'].to_numpy().astype(bool) for m in MODELS}

    # 1. overall rates
    rows = []
    for m in MODELS:
        r = we.cluster_rates(spk, pd.Categorical(['all'] * len(spk)), wd[m]['error'].to_numpy(dtype=float)).iloc[0]
        st = wd[m]['status'].astype(str)
        rows.append({'model': m, 'n_words': int(r.n), 'errors': int(r.errors), 'error_rate': r.rate,
                     'ci_low': r.ci_low, 'ci_high': r.ci_high,
                     'substitution_rate': float((st == 'substitution').mean()),
                     'deletion_rate': float((st == 'deletion').mean())})
    rates = pd.DataFrame(rows)
    rates.to_csv(out / 'word_error_rates.csv', index=False)

    # 2. error by frequency band
    z = ref['zipf'].to_numpy()
    lo = np.floor(np.clip(z, 1, 7.99))
    order = [str(v) for v in range(1, 8)] + ['OOV']
    labels = pd.Categorical(np.where(z > 0, lo.astype(int).astype(str), 'OOV'), categories=order)
    frames = []
    for m in MODELS:
        f = we.cluster_rates(spk, labels, wd[m]['error'].to_numpy(dtype=float))
        f.insert(0, 'model', m)
        frames.append(f)
    freq = pd.concat(frames, ignore_index=True)
    freq['lo'] = [float(v) if v != 'OOV' else np.nan for v in freq.label]
    freq = freq[freq.n > 0]
    freq.to_csv(out / 'error_by_frequency_by_model.csv', index=False)
    fig_frequency(freq, fig_dir)

    # 3. logit per model
    X = we.design_frame(ref)
    terms = we.L_FEATURES + we.C_FEATURES
    std_terms = ['zipf', 'letters', 'rel_position', 'log_n_words', 'log_density',
                 'log_more_frequent_neighbours', 'log_homophones', 'n_variants']
    word_types = pd.Categorical(ref['word'].astype(str)).codes.astype(np.int64)
    frames = []
    for m in MODELS:
        odds, n = we.fit_logit(X, wd[m]['error'].to_numpy(dtype=float), spk, terms, std_terms, word_types)
        odds.insert(0, 'model', m)
        frames.append(odds)
    odds = pd.concat(frames, ignore_index=True)
    odds.to_csv(out / 'logit_odds_ratios_by_model.csv', index=False)
    fig_odds(odds, fig_dir)

    # 4. overlap of errors
    rows = []
    for a in MODELS:
        for b in MODELS:
            if a == b:
                continue
            p, plo, phi = cond_prob(wrong[a], wrong[b], spk, weights)
            rows.append({'given_wrong': a, 'then_wrong': b, 'p_b_wrong_given_a_wrong': p,
                         'ci_low': plo, 'ci_high': phi, 'p_b_wrong': float(wrong[b].mean()),
                         'lift': p / float(wrong[b].mean())})
    overlap = pd.DataFrame(rows)
    overlap.to_csv(out / 'error_overlap.csv', index=False)
    right, rlo, rhi = cond_prob(wrong['base.en'], ~wrong['small.en'], spk, weights)
    right_t, tlo, thi = cond_prob(wrong['tiny.en'], ~wrong['base.en'], spk, weights)
    all_wrong = wrong['tiny.en'] & wrong['base.en'] & wrong['small.en']
    any_wrong = wrong['tiny.en'] | wrong['base.en'] | wrong['small.en']

    # 5. words wrong for all three
    w = pd.DataFrame({'word': ref['word'].astype(str), 'all': all_wrong,
                      **{m: wrong[m] for m in MODELS}})
    g = w.groupby('word')
    top = pd.DataFrame({'occurrences': g.size(), 'wrong_for_all_three': g['all'].sum().astype(int),
                        **{f'rate_{m}': g[m].mean() for m in MODELS}})
    top['share_wrong_for_all_three'] = top.wrong_for_all_three / top.occurrences
    top = top.sort_values(['wrong_for_all_three', 'occurrences'], ascending=False).head(20).reset_index()
    top.to_csv(out / 'top20_wrong_for_all_three.csv', index=False)

    write_summary(out / 'WORDS_SUMMARY.md', dict(
        sanity=sanity, n_tokens=n_tokens, n_nonword=n_nonword, n_words=len(ref), n_spk=n_spk, rates=rates,
        freq=freq, odds=odds, overlap=overlap, right=(right, rlo, rhi), right_t=(right_t, tlo, thi),
        n_all=int(all_wrong.sum()), n_any=int(any_wrong.sum()), top=top, command=command,
        minutes=(time.time() - t0) / 60))
    we.say('done')


def write_summary(path, c):
    r = c['rates'].set_index('model')
    ov = c['overlap'].set_index(['given_wrong', 'then_wrong'])
    odds = c['odds']
    L = ['# Word-level errors across Whisper tiny.en, base.en and small.en (test-other)', '',
         f"Same {int(c['sanity'].clips.iloc[0]):,} clips and {c['n_spk']} speakers for every model. "
         f"{c['n_tokens']:,} reference tokens, of which {c['n_nonword']:,} are non-alphabetic (digits) and excluded, "
         f"leaving {c['n_words']:,} words. Sanity check against the CSVs: "
         f"{int(c['sanity'].error_count_mismatches.sum())} error-count and {int(c['sanity'].word_count_mismatches.sum())} "
         'word-count mismatches across all three files. A word error is a substitution or a deletion of that reference word.', '',
         '## Error rate per word', '']
    for m in MODELS:
        x = r.loc[m]
        L.append(f"- {m}: {100 * x.error_rate:.2f}% (95% speaker-bootstrap CI {100 * x.ci_low:.2f} to {100 * x.ci_high:.2f}); "
                 f"substitutions {100 * x.substitution_rate:.2f}%, deletions {100 * x.deletion_rate:.2f}% of words.")
    f = c['freq']
    lowb = f[(f.label.isin(['1', '2']))].groupby('model')[['errors', 'n']].sum()
    highb = f[(f.label.isin(['6', '7']))].groupby('model')[['errors', 'n']].sum()
    L += ['', '## Frequency', '',
          'Error rate for rare words (Zipf below 3) against common words (Zipf 6 and above): ' + '; '.join(
              f"{m} {100 * (lowb.loc[m].errors / lowb.loc[m].n):.1f}% vs {100 * (highb.loc[m].errors / highb.loc[m].n):.1f}%"
              for m in MODELS) + '. The full table by band is in error_by_frequency_by_model.csv.', '',
          '## Which word properties matter (logit, L+C specification)', '',
          'Same specification as the train-other-500 study: frequency, letters, dictionary status, stop word, position, '
          'plus neighbours, more frequent neighbours, homophones and pronunciation variants. Standard errors are clustered by '
          f"speaker and word type, and there are only {c['n_spk']} speakers, so the intervals are rough.", '']
    for term in ['zipf', 'letters', 'log_density', 'log_more_frequent_neighbours', 'homophone_flag', 'n_variants']:
        s = odds[odds.term == term].set_index('model')
        L.append(f"- {we.FEATURE_LABELS[term]}: " + '; '.join(
            f"{m} {s.loc[m].odds_ratio:.2f} ({s.loc[m].ci_low:.2f} to {s.loc[m].ci_high:.2f})" for m in MODELS) + '.')
    L += ['', '## Do the models fail on the same words?', '']
    for a, b in [('tiny.en', 'base.en'), ('base.en', 'small.en'), ('tiny.en', 'small.en')]:
        x, y = ov.loc[(a, b)], ov.loc[(b, a)]
        L.append(f"- Given {a} is wrong on a word, {b} is wrong {100 * x.p_b_wrong_given_a_wrong:.1f}% of the time "
                 f"(CI {100 * x.ci_low:.1f} to {100 * x.ci_high:.1f}) against {100 * x.p_b_wrong:.1f}% overall, "
                 f"a lift of {x.lift:.1f}x. Reverse direction: {100 * y.p_b_wrong_given_a_wrong:.1f}% against {100 * y.p_b_wrong:.1f}%.")
    rt, rs = c['right_t'], c['right']
    L += [f"- Of base.en's word errors, small.en gets {100 * rs[0]:.1f}% right (CI {100 * rs[1]:.1f} to {100 * rs[2]:.1f}). "
          f"Of tiny.en's errors, base.en gets {100 * rt[0]:.1f}% right.",
          f"- {c['n_all']:,} word tokens are wrong for all three models, out of {c['n_any']:,} wrong for at least one "
          f"({100 * c['n_all'] / c['n_any']:.0f}%).", '',
          '## Word types wrong for all three models (top 20 by count)', '',
          ', '.join(f"{t.word} ({t.wrong_for_all_three} of {t.occurrences})" for t in c['top'].itertuples()) + '.',
          '', 'Several of these are spelling or naming conventions rather than acoustic mistakes, so shared failure does not '
          'by itself mean the audio is hard.', '',
          '## Limits', '',
          f"- Only {c['n_spk']} speakers and {c['n_words']:,} words; rare-word bands are small. Models share "
          'the same decoder family and training data, so overlap is expected.',
          '- Intervals: speaker-cluster bootstrap (1,000 resamples) for rates and overlap probabilities; logit intervals clustered by speaker and word type.',
          '', '## Run', '', f"- Command: `{c['command']}`", f"- Run time: {c['minutes']:.1f} minutes.", '']
    Path(path).write_text('\n'.join(L), encoding='utf-8')


if __name__ == '__main__':
    main()
