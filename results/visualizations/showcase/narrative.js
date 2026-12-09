/* Phonetic Lab 3.0: read-only presentation of committed research outputs. */
'use strict';
const $ = id => document.getElementById(id);
const C = { teal: '#93bcb2', blue: '#829cbb', violet: '#d3ad7c', red: '#d99a9a', muted: '#aeb9bb', grid: '#344044', neutral: '#859295', ink: '#eae8e0' };
const N = Number;
const pct = (v, d = 1) => (100 * N(v)).toFixed(d) + '%';
const pp = (v, d = 2) => (100 * N(v)).toFixed(d);
const integer = v => N(v).toLocaleString('en-US');
const D = {};
const files = {
    evaluation: '../study_v1/evaluation/phonetic_increment.csv',
    development: '../study_v1/development/phonetic_increment.csv',
    devData: '../study_v1/development/dataset_summary.csv',
    testData: '../study_v1/evaluation/dataset_summary.csv',
    frequency: '../../words/error_by_frequency.csv',
    density: '../../words/error_by_density_within_frequency.csv',
    odds: '../../words/logit_odds_ratios.csv',
    same: '../../words/top30_same_sound_substitutions.csv',
    distance: '../../words/substitution_pronunciation_distance.csv',
    similarity: '../../words/consonant_similarity_vs_chance.csv',
    summary: '../../summary_clip_prediction.csv',
    practical: '../../estimation/test_practical.csv',
    wer: '../../cross_model/error_summary.csv',
    agreement: '../../cross_model/agreement.csv',
    reduction: '../../cross_model/paired_reduction.csv',
    deltas: '../../words/model_deltas.csv',
    testMetrics: '../../estimation/test_metrics.csv',
    cvMetrics: '../../estimation/cv_summary.csv',
    testComparisons: '../../estimation/test_comparisons.csv',
    devRanges: '../study_v1/development/wer_ranges.csv', testRanges: '../study_v1/evaluation/wer_ranges.csv',
    devDuration: '../study_v1/development/audio_duration_bins.csv', testDuration: '../study_v1/evaluation/audio_duration_bins.csv',
    devMetrics: '../study_v1/development/model_metrics.csv',
    topWords: '../../words/top30_error_words.csv', topPairs: '../../words/top30_substitution_pairs.csv',
    consonantMatrix: '../../words/consonant_confusion_matrix.csv', transfer: '../../estimation/transfer.csv',
    difficultyTransfer: '../../cross_model/difficulty_transfer.csv',
    wordOverlap: '../../cross_model/error_overlap.csv', crossFrequency: '../../cross_model/error_by_frequency_by_model.csv',
    crossOdds: '../../cross_model/logit_odds_ratios_by_model.csv', persistentWords: '../../cross_model/top20_wrong_for_all_three.csv'
};
// CSV parser handles quoted commas, line breaks, doubled quotes and CRLF.
function csv(text) {
    text = text.replace(/^\uFEFF/, '');
    const rows = [];
    let row = [], field = '', quoted = false;
    for (let i = 0; i < text.length; i++) {
        const c = text[i];
        if (quoted) {
            if (c === '"' && text[i + 1] === '"') {
                field += '"';
                i++;
            }
            else if (c === '"')
                quoted = false;
            else
                field += c;
        }
        else if (c === '"' && field === '')
            quoted = true;
        else if (c === ',') {
            row.push(field);
            field = '';
        }
        else if (c === '\n' || c === '\r') {
            if (c === '\r' && text[i + 1] === '\n')
                i++;
            row.push(field);
            rows.push(row);
            row = [];
            field = '';
        }
        else
            field += c;
    }
    if (quoted)
        throw Error('Unterminated CSV quote');
    if (row.length || field) {
        row.push(field);
        rows.push(row);
    }
    const header = rows.shift();
    if (!header)
        throw Error('Empty CSV');
    return rows.filter(r => r.some(x => x !== '')).map((r, i) => {
        if (r.length !== header.length)
            throw Error('CSV row ' + (i + 2) + ' has unexpected length');
        return Object.fromEntries(header.map((h, j) => [h, r[j]]));
    });
}
async function read(path) {
    const r = await fetch(path, { cache: 'no-cache' });
    if (!r.ok)
        throw Error(path + ': HTTP ' + r.status);
    return csv(await r.text());
}
function node(tag, text, cls) {
    const n = document.createElement(tag);
    if (text !== undefined)
        n.textContent = text;
    if (cls)
        n.className = cls;
    return n;
}
function set(id, text) { $(id).textContent = text; }
function stats(id, items) {
    $(id).replaceChildren(...items.map(([label, value]) => {
        const e = node('div', undefined, 'stat');
        e.append(node('span', label), node('strong', value));
        return e;
    }));
}
function fail(e) {
    console.error(e);
    const s = $('release-status');
    if (s) {
        s.textContent = 'Some saved results could not be displayed: ' + e.message;
        s.classList.add('error');
    }
}
// Keep keyboard focus on the same control while switching related views.
function tabs(id, render, initial) {
    const root = $(id), buttons = [...root.querySelectorAll('button[data-view]')];
    let selected = initial || buttons.find(b => b.getAttribute('aria-pressed') === 'true')?.dataset.view || buttons[0].dataset.view;
    async function select(v) {
        selected = v;
        buttons.forEach(b => b.setAttribute('aria-pressed', String(b.dataset.view === v)));
        try {
            await render(v);
        }
        catch (e) {
            fail(e);
        }
    }
    buttons.forEach(b => b.addEventListener('click', () => select(b.dataset.view)));
    return { select, start: () => select(selected) };
}
const axis = { gridcolor: C.grid, zerolinecolor: C.muted, automargin: true, tickfont: { size: 11 } };
async function plot(id, traces, layout = {}) {
    const n = $(id);
    const { xaxis = {}, yaxis = {}, ...other } = layout;
    await Plotly.react(n, traces, {
        paper_bgcolor: 'transparent', plot_bgcolor: 'transparent',
        font: { family: 'Geist,system-ui,sans-serif', color: C.muted, size: 12 },
        margin: { l: 42, r: 30, t: 16, b: 50 }, showlegend: false,
        hoverlabel: { bgcolor: '#1b2226', font: { color: '#eae8e0' } },
        ...other, xaxis: { ...axis, ...xaxis }, yaxis: { ...axis, ...yaxis }
    }, { responsive: true, displayModeBar: false, displaylogo: false });
}
function errorBars(values, low, high) {
    return { type: 'data', symmetric: false, array: values.map((v, i) => Math.max(0, high[i] - v)),
        arrayminus: values.map((v, i) => Math.max(0, v - low[i])), color: C.muted, thickness: 1.2, width: 4 };
}
function bars(labels, values, colors, lo, hi, digits = 1, suffix = '') {
    return { type: 'bar', orientation: 'h', y: labels, x: values, marker: { color: colors },
        text: values.map(v => v.toFixed(digits) + suffix), textposition: 'auto',
        insidetextfont: { color: '#121619', size: 12 }, outsidetextfont: { color: '#eae8e0', size: 11 },
        error_x: lo && hi ? errorBars(values, lo, hi) : undefined,
        hovertemplate: '%{y}<br>%{x:.' + digits + 'f}' + suffix + '<extra></extra>' };
}
function horizontal(max, title) {
    return { margin: { l: 8, r: 25, t: 10, b: 50 }, yaxis: { autorange: 'reversed', automargin: true, showgrid: false },
        xaxis: { range: [0, max], title: { text: title }, rangemode: 'tozero' } };
}
async function hypothesis() {
    const primary = stage => D[stage].find(x => x.control_model === 'hist_gradient_boosting' && x.extended_config === 'all');
    // A shared x-axis makes the scale of the two stages comparable.
    const max = Math.max(...['development', 'evaluation'].flatMap(s => [Math.abs(N(primary(s).delta_ci_low) * 100), Math.abs(N(primary(s).delta_ci_high) * 100)])) * 1.25;
    await tabs('hypothesis-views', async (stage) => {
        const r = primary(stage);
        stats('hypothesis-metrics', [['Paired MAE improvement', pp(r.delta_mae, 3) + ' pp'], ['Text + coverage', pp(r.control_mae, 3) + ' pp'], ['With phonetics', pp(r.extended_mae, 3) + ' pp']]);
        const v = N(r.delta_mae) * 100, lo = N(r.delta_ci_low) * 100, hi = N(r.delta_ci_high) * 100;
        await plot('hypothesis-plot', [{ type: 'scatter', mode: 'markers', x: [v], y: [0], marker: { size: 12, color: C.teal }, error_x: errorBars([v], [lo], [hi]),
                customdata: [[lo, hi]], hovertemplate: 'Improvement %{x:.4f} pp<br>95% CI %{customdata[0]:.4f} to %{customdata[1]:.4f}<extra></extra>' }], { xaxis: { range: [-max, max], title: { text: 'Change in MAE (pp) · positive is better' }, zeroline: true, zerolinewidth: 2 }, yaxis: { range: [-1, 1], showticklabels: false, showgrid: false, zeroline: false }, margin: { l: 16, r: 16, t: 12, b: 50 } });
        set('hypothesis-note', (stage === 'evaluation' ? 'Frozen independent comparison, 33 speakers; paired sign-flip p = ' + N(r.p_value).toFixed(3) : 'Speaker-grouped out-of-fold development, 1,166 speakers') + '. The 95% speaker-bootstrap interval spans zero (' + pp(r.delta_ci_low, 3) + ' to ' + pp(r.delta_ci_high, 3) + ' pp). No detectable incremental gain; this is not proof of equivalence.');
    }).start();
}
async function lab() {
    const map = { 'L -> L+C': 'Lexical → + confusability', 'L -> L+S': 'Lexical → + sounds', 'L+C -> L+C+S': 'Confusability → + sounds', 'L+S -> L+C+S': 'Sounds → + confusability', 'L+P -> L+S (extra)': 'Phone count → sound identity' };
    const wordTab = tabs('lab-word-views', async (g) => {
        const r = D.deltas.filter(x => x.grouping === g && x.model === 'boosting'), v = r.map(x => N(x.delta_log_loss)), lo = r.map(x => N(x.ci_low)), hi = r.map(x => N(x.ci_high));
        await plot('lab-word-plot', [{ type: 'scatter', mode: 'markers', x: v, y: r.map(x => map[x.comparison] || x.comparison), marker: { color: lo.map(x => x > 0 ? C.teal : C.neutral), size: 9 }, error_x: errorBars(v, lo, hi), customdata: r.map((x, i) => [lo[i], hi[i], pct(x.relative_to_control, 2)]), hovertemplate: '%{y}<br>Δ log-loss %{x:.5f}<br>95% CI %{customdata[0]:.5f}–%{customdata[1]:.5f}<br>%{customdata[2]} relative improvement<extra></extra>' }], { xaxis: { title: { text: 'Held-out log-loss reduction' }, zeroline: true }, yaxis: { autorange: 'reversed', showgrid: false } });
        set('lab-word-note', g === 'word_type' ? 'Unseen word types: each sound representation improves lexical controls slightly, but neither has a detectable additional gain beyond the other.' : 'Unseen speakers: word types can recur across folds. Gains are larger than with word-type holdouts.');
    });
    const estimationTab = tabs('lab-estimate-views', async (stage) => {
        const source = D[stage + 'Metrics'], r = source.filter(x => x.model === 'hist_gradient_boosting' || x.model === 'median' || x.model === 'mean');
        const names = { median_constant: 'Median baseline', mean_constant: 'Mean baseline', reference_text: 'Reference features', confidence_only: 'Confidence + duration', hypothesis_text: 'Output text only', hypothesis_all: 'Full reference-free', upper_bound: 'Combined' };
        const v = r.map(x => 100 * N(x.mae)), lo = r.map(x => 100 * N(x.mae_ci_low)), hi = r.map(x => 100 * N(x.mae_ci_high));
        await plot('lab-estimate-plot', [bars(r.map(x => names[x.config] || x.config), v, r.map(x => x.config === 'hypothesis_all' ? C.teal : x.model === 'median' || x.model === 'mean' ? C.neutral : C.blue), lo, hi, 2)], horizontal(Math.max(...hi) * 1.16, 'MAE (percentage points)'));
        set('lab-estimate-note', stage === 'test' ? 'Independent test, fixed gradient boosting configuration; no selection on test.' : 'Speaker-grouped out-of-fold development; intervals resample speakers.');
    });
    const crossTab = tabs('lab-cross-views', async (view) => {
        if (view === 'wer') {
            const r = D.wer, x = r.map(v => 100 * N(v.corpus_wer));
            await plot('lab-cross-plot', [bars(r.map(x => x.model), x, [C.neutral, C.blue, C.teal], r.map(x => 100 * N(x.corpus_wer_ci_low)), r.map(x => 100 * N(x.corpus_wer_ci_high)), 1, '%')], horizontal(20, 'Corpus WER (%)'));
        }
        else {
            const r = D.agreement, labels = r.map(x => x.model_a + ' / ' + x.model_b);
            if (view === 'rank')
                await plot('lab-cross-plot', [{ type: 'bar', orientation: 'h', y: labels, x: r.map(x => N(x.clip_spearman)), name: 'Clip ranks', marker: { color: C.blue } }, { type: 'bar', orientation: 'h', y: labels, x: r.map(x => N(x.speaker_spearman)), name: 'Speaker ranks', marker: { color: C.teal } }], { ...horizontal(1, 'Spearman correlation'), barmode: 'group', showlegend: true, legend: { orientation: 'h', y: 1.1 }, margin: { l: 8, r: 20, t: 35, b: 45 } });
            else
                await plot('lab-cross-plot', [bars(labels, r.map(x => 100 * N(x.worst10_overlap)), C.teal, null, null, 1, '%')], { ...horizontal(100, 'Worst 10% overlap (%)'), shapes: [{ type: 'line', x0: 10, x1: 10, yref: 'paper', y0: 0, y1: 1, line: { color: C.muted, dash: 'dot' } }] });
        }
        set('lab-cross-note', view === 'overlap' ? 'Dashed line: 10% expected overlap by chance.' : 'Comparisons use the same independent test recordings and speakers.');
    });
    const areas = { word: ['word-evidence', wordTab], estimate: ['estimation-evidence', estimationTab], cross: ['model-evidence', crossTab] };
    const fromHash = Object.keys(areas).find(k => '#' + areas[k][0] === location.hash) || 'word';
    await tabs('lab-areas', async (v) => { for (const [k, [id]] of Object.entries(areas))
        $(id).hidden = k !== v; await areas[v][1].start(); }, fromHash).start();
}
async function dataset() {
    const dev = D.devData[0], test = D.testData[0];
    set('dataset-summary', pct(dev.mean_wer) + ' → ' + pct(test.mean_wer) + ' mean clip WER.');
    await tabs('dataset-views', async (view) => {
        if (view === 'wer') {
            set('dataset-title','Independent recordings have higher mean clip WER');
            const traces = [['Development', D.devRanges, C.blue], ['Independent test', D.testRanges, C.teal]].map(([name, r, color]) => { const n = r.reduce((a, b) => a + N(b.clips), 0); return { type: 'bar', name, x: r.map(x => x.wer_range), y: r.map(x => 100 * N(x.clips) / n), customdata: r.map(x => integer(x.clips)), marker: { color }, hovertemplate: '%{x}<br>%{y:.2f}% of split<br>%{customdata} clips<extra>' + name + '</extra>' }; });
            await plot('dataset-plot', traces, { barmode: 'group', showlegend: true, legend: { orientation: 'h', y: 1.12 }, margin: { l: 42, r: 15, t: 35, b: 60 }, xaxis: { type: 'category', title: { text: 'Observed WER (proportion)' }, tickangle: -18 }, yaxis: { title: { text: 'Share of split (%)' }, rangemode: 'tozero' } });
            set('dataset-note', 'WER above 100% is valid when insertions are numerous. Independent data are harder on average; the share of error-free clips can also differ across splits. Hover to see exact counts.');
        }
        else {
            const traces = [['Development', D.devDuration, C.blue], ['Independent test', D.testDuration, C.teal]].map(([name, r, color]) => { const n = r.reduce((a, b) => a + N(b.count), 0); return { type: 'scatter', mode: 'lines', name, x: r.flatMap(x => [N(x.left), N(x.right)]), y: r.flatMap(x => Array(2).fill(100 * N(x.count) / (n * (N(x.right) - N(x.left))))), customdata: r.flatMap(x => Array(2).fill([N(x.left).toFixed(2), N(x.right).toFixed(2), integer(x.count)])), marker: { color, size: 5 }, line: { color, width: 2 }, hovertemplate: '%{customdata[0]}–%{customdata[1]} s<br>%{y:.2f}% per second<br>%{customdata[2]} clips<extra>' + name + '</extra>' }; });
            await plot('dataset-plot', traces, { showlegend: true, legend: { orientation: 'h', y: 1.12 }, margin: { l: 42, r: 15, t: 35, b: 50 }, xaxis: { title: { text: 'Clip duration (seconds)' } }, yaxis: { title: { text: 'Density (% per second)' }, rangemode: 'tozero' } });
            set('dataset-note', 'Saved duration bins, normalized by the split size and bin width so different bin widths are comparable. ');
        }
    }).start();
}
const familyNames = { ridge: 'Ridge', random_forest: 'Random forest', hist_gradient_boosting: 'Gradient boosting', mlp: 'Neural network' };
async function families() {
    const names = Object.keys(familyNames), labels = names.map(k => familyNames[k]);
    await tabs('families-views', async (view) => {
        if (view === 'mae') {
            const r = D.devMetrics, configurations = [['text_coverage', 'Text + coverage', C.blue], ['all', '+ phonetics', C.teal]];
            const points = configurations.map(([key, name, color]) => ({ type: 'scatter', mode: 'markers', name, y: labels, x: names.map(m => 100 * N(r.find(v => v.model === m && v.feature_config === key).mae)), marker: { color, size: 10, symbol: key === 'all' ? 'diamond' : 'circle-open' }, hovertemplate: '%{y}<br>%{x:.4f} pp MAE<extra>' + name + '</extra>' }));
            const baseline = 100 * N(r.find(v => v.model === 'median' && v.feature_config === 'constant').mae);
            const lines = labels.map((l, i) => ({ type: 'scatter', mode: 'lines', x: points.map(p => p.x[i]), y: [l, l], line: { color: C.neutral, width: 1.5 }, hoverinfo: 'skip', showlegend: false }));
            await plot('families-plot', [...lines, ...points], { showlegend: true, legend: { orientation: 'h', y: 1.15 }, margin: { l: 10, r: 25, t: 40, b: 48 }, xaxis: { title: { text: 'Out-of-fold MAE (pp)' } }, yaxis: { autorange: 'reversed', showgrid: false }, shapes: [{ type: 'line', xref: 'x', yref: 'paper', x0: baseline, x1: baseline, y0: 0, y1: 1, line: { color: C.muted, dash: 'dot' } }], annotations: [{ x: baseline, yref: 'paper', y: 1, text: 'Median guess', showarrow: false, yshift: 10, font: { size: 10, color: C.muted } }] });
            set('families-note', 'Five speaker-grouped development folds. Gradient boosting was chosen for the primary comparison. The baseline is the saved median guess. No test-set model selection is performed here.');
        }
        else {
            const r = names.map(m => D.development.find(x => x.control_model === m && x.extended_config === 'all')), v = r.map(x => 100 * N(x.delta_mae)), lo = r.map(x => 100 * N(x.delta_ci_low)), hi = r.map(x => 100 * N(x.delta_ci_high));
            await plot('families-plot', [{ type: 'scatter', mode: 'markers', x: v, y: labels, marker: { size: 10, color: names.map(m => m === 'hist_gradient_boosting' ? C.teal : C.blue) }, error_x: errorBars(v, lo, hi), customdata: r.map((x, i) => [lo[i], hi[i]]), hovertemplate: '%{y}<br>%{x:.4f} pp improvement<br>95% CI %{customdata[0]:.4f} to %{customdata[1]:.4f}<extra></extra>' }], { xaxis: { title: { text: 'Paired MAE reduction (pp)' }, zeroline: true }, yaxis: { autorange: 'reversed', showgrid: false } });
            set('families-note', 'Development-only contrasts with speaker-bootstrap intervals. Some weaker families gain slightly, but the best family has a near-zero increment. This is exploratory evidence; the fixed independent comparison is above.');
        }
    }).start();
}
const deltaNames = { 'L -> L+C': 'Lexical → + confusability', 'L -> L+S': 'Lexical → + sounds', 'L+C -> L+C+S': 'Confusability → + sounds', 'L+S -> L+C+S': 'Sounds → + confusability', 'L+P -> L+S (extra)': 'Phone count → sound identity' };
async function confusionMatrix(root) {
    const chart = node('div', undefined, 'chart matrix-chart');
    chart.id = 'sound-matrix';
    root.append(chart);
    const detail = node('p', 'Select a cell to inspect a recorded consonant substitution.', 'readout');
    root.append(detail);
    const r = D.consonantMatrix, phones = Object.keys(r[0]).filter(k => k !== ''), labels = r.map(x => x['']);
    const counts = r.map(x => phones.map(p => N(x[p])));
    const shares = counts.map(row => { const n = row.reduce((a, b) => a + b, 0); return row.map((v, j) => phones[j] === labels[counts.indexOf(row)] ? null : n ? 100 * v / n : 0); });
    await plot('sound-matrix', [{ type: 'heatmap', x: phones, y: labels, z: shares, customdata: counts, colorscale: [[0, '#1b2226'], [.25, '#385352'], [1, C.teal]], colorbar: { title: { text: 'Row %' }, thickness: 12 }, hoverongaps: false, hovertemplate: 'Reference %{y} → %{x}<br>%{customdata} substitutions<br>%{z:.1f}% of row<extra></extra>' }], { margin: { l: 45, r: 18, t: 10, b: 55 }, xaxis: { title: { text: 'Hypothesis consonant' }, tickangle: -45, side: 'bottom' }, yaxis: { title: { text: 'Reference consonant' }, autorange: 'reversed' } });
    if (chart.on)
        chart.on('plotly_click', e => { const q = e.points[0]; detail.textContent = q.y + ' → ' + q.x + ' · ' + integer(q.customdata) + ' observed substitutions · ' + N(q.z).toFixed(1) + '% of substitutions away from ' + q.y + ' to another consonant.'; });
    set('matrix-note', 'Row-normalized observed consonant-to-consonant substitution counts. Each row is conditional on a consonant being substituted with another consonant, not a probability of error for all occurrences. Diagonal zeros are structural; the plot excludes correct recognitions.');
}
async function wordexamples() {
    await tabs('wordexamples-views', async (view) => {
        const rate = view === 'rate', r = (rate ? D.topWords : D.topPairs).slice(0, 12), labels = r.map(x => rate ? x.word : x.ref_word + ' → ' + x.hyp_word), values = r.map(x => rate ? 100 * N(x.rate) : N(x.count));
        const traces = rate ? [{ type: 'bar', orientation: 'h', name: 'Substitutions', y: labels, x: r.map(x => 100 * N(x.substitutions) / N(x.n)), marker: { color: C.blue }, hovertemplate: '%{y}<br>%{x:.1f}% substituted<extra></extra>' }, { type: 'bar', orientation: 'h', name: 'Deletions', y: labels, x: r.map(x => 100 * N(x.deletions) / N(x.n)), marker: { color: C.violet }, hovertemplate: '%{y}<br>%{x:.1f}% deleted<extra></extra>' }] : [bars(labels, values, C.teal, null, null, 0)];
        await plot('wordexamples-plot', traces, { ...horizontal(rate ? 105 : Math.max(...values) * 1.16, rate ? 'Share of reference-word occurrences (%)' : 'Recorded substitutions'), barmode: 'stack', showlegend: rate, legend: { orientation: 'h', y: 1.08 }, margin: { l: 10, r: 20, t: rate ? 32 : 12, b: 45 } });
        function detail(i) { const x = r[i]; if (!x)
            return; set('wordexamples-detail', rate ? x.word + ' · ' + integer(x.errors) + ' errors / ' + integer(x.n) + ' occurrences (' + pct(x.rate) + '); ' + integer(x.substitutions) + ' substitutions, ' + integer(x.deletions) + ' deletions. Most frequent replacement: ' + (x.top_substitution || 'not saved') + ' (' + integer(x.top_substitution_count) + ' occurrences).' : x.ref_word + ' → ' + x.hyp_word + ' · ' + integer(x.count) + ' substitutions out of ' + integer(x.word_occurrences) + ' occurrences of the reference word (' + pct(x.share_of_word_occurrences, 2) + ').'); }
        detail(0);
        const chart = $('wordexamples-plot');
        if (chart.removeAllListeners)
            chart.removeAllListeners('plotly_click');
        if (chart.on)
            chart.on('plotly_click', e => detail(e.points[0].pointNumber));
        set('wordexamples-note', rate ? 'Highest saved word error rates (minimum 200 reference occurrences). Spelling conventions and names can produce high rates without demonstrating an acoustic failure. Hover or select a bar to see the breakdown.' : 'Most frequent substitution pairs by absolute count. Frequent words have more opportunities to be misrecognized; these are not ranked by conditional error probability.');
    }).start();
}
// Log1p preserves zeros and extreme WER values while preventing a few clips
// above 100% from compressing the entire cloud. Hover reports original WER.
const stretch = v => Math.log1p(v), ticks = [0, .05, .1, .25, .5, 1, 2, 3];
function groupedPoints(rows, a, b) {
    const g = new Map();
    for (const r of rows) {
        const key = r[1];
        if (!g.has(key))
            g.set(key, { id: key, n: 0, a: 0, b: 0 });
        const p = g.get(key);
        p.n++;
        p.a += r[a];
        p.b += r[b];
    }
    return [...g.values()].map(p => ({ id: p.id, n: p.n, a: p.a / p.n, b: p.b / p.n }));
}
function scatterData(rows, a, b, group) { return group ? groupedPoints(rows, a, b) : rows.map(r => ({ id: r[0], a: r[a], b: r[b], n: 1 })); }
function scatterLayout(points, x, y) { const max = Math.max(.1, ...points.flatMap(r => [r.a, r.b])) * 1.05, limit = stretch(max), t = ticks.filter(v => v <= max); const ax = { range: [0, limit], tickvals: t.map(stretch), ticktext: t.map(v => pct(v, 0)), zeroline: false }; return { xaxis: { ...ax, title: { text: x } }, yaxis: { ...ax, title: { text: y }, scaleanchor: 'x', scaleratio: 1 }, margin: { l: 55, r: 25, t: 12, b: 52 }, shapes: [{ type: 'line', x0: 0, x1: limit, y0: 0, y1: limit, line: { color: C.muted, dash: 'dot' } }] }; }
function scatterTrace(points, group) { return { type: 'scatter', mode: 'markers', x: points.map(r => stretch(r.a)), y: points.map(r => stretch(r.b)), customdata: points.map(r => [r.id, pct(r.a, 2), pct(r.b, 2), integer(r.n)]), marker: { color: C.teal, size: group ? 9 : 5, opacity: group ? .85 : .26 }, hovertemplate: '%{customdata[0]}<br>x: %{customdata[1]} · y: %{customdata[2]}<br>%{customdata[3]} clips<extra></extra>' }; }
async function diagnostic() {
    const r = D.practical.find(x => x.model === 'hist_gradient_boosting' && x.config === 'hypothesis_all'), m = D.testMetrics.find(x => x.model === 'hist_gradient_boosting' && x.config === 'hypothesis_all');
    stats('diagnostic-key', [['Clip Pearson r', N(m.pearson).toFixed(2)], ['Speaker Pearson r', N(r.speaker_mean_pearson).toFixed(2)], ['Mean predicted / actual', pct(r.mean_predicted_wer) + ' / ' + pct(r.mean_actual_wer)]]);
    await tabs('diagnostic-views', async (view) => {
        const rows = D.clipData;
        if (view === 'calibration') {
            const sorted = [...rows].sort((a, b) => a[4] - b[4]), bins = Array.from({ length: 10 }, (_, i) => sorted.slice(Math.floor(i * sorted.length / 10), Math.floor((i + 1) * sorted.length / 10))), points = bins.map((b, i) => ({ id: 'Decile ' + (i + 1), n: b.length, a: b.reduce((s, r) => s + r[4], 0) / b.length, b: b.reduce((s, r) => s + r[2], 0) / b.length }));
            const max = Math.max(...points.flatMap(p => [p.a, p.b])) * 1.1;
            await plot('diagnostic-plot', [{ type: 'scatter', mode: 'lines+markers', x: points.map(p => 100 * p.a), y: points.map(p => 100 * p.b), text: points.map(p => p.id + ' · ' + p.n + ' clips'), marker: { color: C.teal, size: 8 }, line: { color: C.teal }, hovertemplate: '%{text}<br>Mean predicted %{x:.1f}%<br>Mean actual %{y:.1f}%<extra></extra>' }], { xaxis: { title: { text: 'Mean predicted WER (%)' }, range: [0, 100 * max] }, yaxis: { title: { text: 'Mean actual WER (%)' }, range: [0, 100 * max] }, shapes: [{ type: 'line', x0: 0, x1: 100 * max, y0: 0, y1: 100 * max, line: { color: C.muted, dash: 'dot' } }] });
            set('diagnostic-note', 'Descriptive reliability view: ten equal-count bins of the saved predictions, each showing mean predicted and actual WER. Points above the diagonal indicate underprediction. No recalibration or fitting occurs; values are computed from the saved rounded prediction export.');
        }
        else {
            const group = view === 'speakers', points = scatterData(rows, 4, 2, group);
            await plot('diagnostic-plot', [group ? scatterTrace(points, true) : densityTrace(points)], scatterLayout(points, 'Predicted WER', 'Actual WER'));
            set('diagnostic-note', (group ? 'Each point is a speaker (unweighted mean of their clips).' : 'All held-out recordings are binned; color intensity encodes log(1 + count).') + ' The dotted line is exact agreement. Axes use log(1 + WER), labeled in original WER percentages. Hover inspects the point or bin count.');
        }
    }).start();
}
let activePair = 'base.en|small.en', refreshPersistence = null;
async function persistence() {
    const indices = { 'tiny.en': 5, 'base.en': 6, 'small.en': 7 };
    let view = 'clips';
    async function render() {
        set('persistence-pair', view === 'transfer' ? 'All three model sizes' : activePair.split('|').map(modelLabel).join(' → '));
        if (view === 'transfer') {
            const labels = ['tiny.en', 'base.en', 'small.en'], r = labels.map(m => D.transfer.find(x => x.model_size === m)), q = labels.map(m => D.difficultyTransfer.find(x => x.target_model === m));
            await plot('persistence-plot', [{ type: 'bar', name: 'Median guess', x: labels, y: r.map(x => 100 * N(x.median_baseline_mae)), marker: { color: C.neutral } }, { type: 'bar', name: 'Correct-transcript model', x: labels, y: q.map(x => 100 * N(x.mae)), marker: { color: C.blue } }, { type: 'bar', name: 'Reference-free model', x: labels, y: r.map(x => 100 * N(x.mae)), marker: { color: C.teal } }], { barmode: 'group', showlegend: true, legend: { orientation: 'h', y: 1.13 }, margin: { l: 45, r: 12, t: 40, b: 45 }, yaxis: { title: { text: 'MAE (percentage points)' }, rangemode: 'tozero' } });
            set('persistence-note', 'Exploratory transfer: the base.en-trained predictors are applied unchanged to the other model sizes. Compare with the median benchmark for each target. The correct-transcript predictor does not beat the median on small.en; the reference-free predictor does. Confidence may not be calibrated equivalently across sizes.');
        }
        else {
            const [a, b] = activePair.split('|'), group = view === 'speakers', points = scatterData(D.clipData, indices[a], indices[b], group);
            await plot('persistence-plot', [group ? scatterTrace(points, true) : densityTrace(points)], scatterLayout(points, a + ' WER', b + ' WER'));
            set('persistence-note', (group ? 'Each point is a speaker; means are clip-weighted within that speaker.' : 'Matched test-other recordings are binned; color intensity encodes log(1 + count).') + ' Below the diagonal: lower WER with ' + b + '. Above: higher WER. Axes use log(1 + WER), labeled in original percentages. No selection changes the fixed overlap result.');
        }
    }
    refreshPersistence = render;
    await tabs('persistence-views', async (v) => { view = v; await render(); }).start();
}
// Drawn values come from the CSV rows, never from editorial mockups.
const MODELS = ['tiny.en', 'base.en', 'small.en'];
const modelLabel = m => m.split('.')[0][0].toUpperCase() + m.split('.')[0].slice(1);
const colors = [C.blue, C.violet, C.teal];
function onPlot(id, callback) { const chart = $(id); chart.removeAllListeners?.('plotly_click'); chart.on?.('plotly_click', callback); }
function selectedButton(id, value) { for (const b of $(id).querySelectorAll('button[data-view]'))
    b.setAttribute('aria-pressed', String(b.dataset.view === value)); }
function lazy(id, render) { const el = $(id); let started = false; el.addEventListener('toggle', async () => { if (!el.open)
    return; try {
    if (!started) {
        await render();
        started = true;
    }
    else {
        if (id === 'persistence-detail' && refreshPersistence)
            await refreshPersistence();
        for (const plot of el.querySelectorAll('.js-plotly-plot'))
            await Plotly.Plots.resize(plot);
    }
}
catch (e) {
    fail(e);
} }); }
function options(id, items, onChange) { const el = $(id); el.replaceChildren(...items.map(([value, label]) => { const o = node('option', label); o.value = value; return o; })); el.addEventListener('change', () => onChange(el.value)); }
function intervalTrace(rows, labels, center, low, high, color, scale = 1) { const v = rows.map(r => N(r[center]) * scale), lo = rows.map(r => N(r[low]) * scale), hi = rows.map(r => N(r[high]) * scale); return { type: 'scatter', mode: 'markers', x: v, y: labels, marker: { color, size: 9 }, error_x: errorBars(v, lo, hi), customdata: rows.map((r, i) => [lo[i], hi[i]]), hovertemplate: '%{y}<br>%{x:.4f}<br>95% CI %{customdata[0]:.4f} to %{customdata[1]:.4f}<extra></extra>' }; }
// Illustrative raw-word alignment; authoritative scoring remains in the CSV.
function alignment(a, b) { const A = a.trim().split(/\s+/).filter(Boolean), B = b.trim().split(/\s+/).filter(Boolean), norm = s => s.toLowerCase().replace(/[^\p{L}\p{N}']/gu, ''); if (A.length * B.length > 200000)
    return null; const dp = Array.from({ length: A.length + 1 }, () => new Uint32Array(B.length + 1)); for (let i = A.length; i >= 0; i--)
    for (let j = B.length; j >= 0; j--)
        dp[i][j] = i === A.length ? B.length - j : j === B.length ? A.length - i : Math.min(dp[i + 1][j + 1] + (norm(A[i]) === norm(B[j]) ? 0 : 1), dp[i + 1][j] + 1, dp[i][j + 1] + 1); let i = 0, j = 0, out = []; while (i < A.length || j < B.length) {
    if (i < A.length && j < B.length && dp[i][j] === dp[i + 1][j + 1] + (norm(A[i]) === norm(B[j]) ? 0 : 1)) {
        const k = norm(A[i]) === norm(B[j]) ? 'match' : 'sub';
        out.push([A[i++], B[j++], k]);
    }
    else if (i < A.length && dp[i][j] === 1 + dp[i + 1][j])
        out.push([A[i++], null, 'del']);
    else
        out.push([null, B[j++], 'ins']);
} return out; }
function transcript(label, text, output = false, aligned = null) { const b = node('div', undefined, 'transcript-block' + (output ? ' transcript-output' : '')), p = node('p'); if (aligned) {
    for (const t of aligned) {
        const word = t[output ? 1 : 0];
        if (word !== null)
            p.append(node('span', word, 'diff-' + t[2]), document.createTextNode(' '));
    }
}
else
    p.textContent = text.trim(); b.append(node('div', label, 'eyebrow'), p); return b; }
function clipOutput(c, m, aligned) { const r = c.models[m], b = node('div'); b.append(transcript(modelLabel(m) + ' · Whisper output', r.predicted_text, true, aligned), node('p', pct(r.wer) + ' WER · ' + r.substitutions + ' substitutions · ' + r.deletions + ' deletions · ' + r.insertions + ' insertions', 'caption')); return b; }
async function cases() { const first = D.cases[0], a = alignment(first.reference, first.models['base.en'].predicted_text); $('opening-case').replaceChildren(node('div', 'A recorded example', 'eyebrow'), transcript('Reference', first.reference, false, a), clipOutput(first, 'base.en', a), node('p', 'Selected test clip · illustrative alignment; official WER above.', 'caption')); let model = 'base.en'; function render() { const c = D.cases.find(x => x.id === $('case-choice').value) || first, aligned = alignment(c.reference, c.models[model].predicted_text); $('case-ref').replaceChildren(transcript('Reference · ' + c.id, c.reference, false, aligned)); $('case-output').replaceChildren(clipOutput(c, model, aligned)); } options('case-choice', D.cases.map(c => [c.id, c.label]), render); await tabs('case-models', m => { model = m; render(); }).start(); }
const bands = [{ id: '<3', label: '<3', lo: 1, hi: 3 }, { id: '3-4', label: '3–4', lo: 3, hi: 4 }, { id: '4-5', label: '4–5', lo: 4, hi: 5 }, { id: '5-6', label: '5–6', lo: 5, hi: 6 }, { id: '>=6', label: '≥6', lo: 6, hi: 8 }];
function groupFrequency(rows, match) { const a = rows.filter(r => r.band !== 'OOV' && match(r)), n = a.reduce((s, r) => s + N(r.n), 0), errors = a.reduce((s, r) => s + N(r.errors), 0); return { n, rate: errors / n }; }
async function word() {
    const f = D.frequency.filter(r => r.band !== 'OOV'), rare = groupFrequency(f, r => N(r.lo) < 3), common = groupFrequency(f, r => N(r.lo) >= 6), oov = D.frequency.find(r => r.band === 'OOV');
    set('word-key', (rare.rate / common.rate).toFixed(1) + '×');
    set('word-support', pct(rare.rate) + ' error for rare words vs ' + pct(common.rate) + ' for common words.');
    set('word-note', 'Zipf 3 = once per million words; 6 = once per thousand. Frequency-list OOV: ' + pct(oov.rate) + ' error (' + integer(oov.n) + ' tokens).');
    let selected = '4-5';
    const y = f.map(r => N(r.rate) * 100), max = Math.ceil(Math.max(...D.density.filter(r => r.rate !== '').map(r => 100 * N(r.ci_high))) / 10) * 10;
    const buttonRoot = $('frequency-bands');
    for (const b of bands) {
        const n = node('button', b.label);
        n.type = 'button';
        n.dataset.view = b.id;
        n.addEventListener('click', () => render(b.id).catch(fail));
        buttonRoot.append(n);
    }
    async function render(id) { selected = id; selectedButton('frequency-bands', id); const band = bands.find(b => b.id === id), r = D.density.filter(x => x.freq_band === id), v = r.map(x => x.rate === '' ? null : N(x.rate) * 100); set('density-title', 'Zipf ' + band.label + ' · phonetic neighbours'); await Promise.all([plot('word-plot', [{ type: 'scatter', mode: 'lines+markers', x: f.map(r => N(r.lo) + .25), y, marker: { color: C.teal, size: 8 }, line: { color: C.teal, width: 2.5 }, customdata: f.map(r => [r.band, integer(r.n), pct(r.ci_low), pct(r.ci_high)]), hovertemplate: 'Zipf %{customdata[0]}<br>%{y:.1f}% error · %{customdata[1]} tokens<br>95% CI %{customdata[2]}–%{customdata[3]}<extra></extra>' }, { type: 'scatter', mode: 'markers', x: bands.map(b => (b.lo + b.hi) / 2), y: bands.map(() => 2), marker: { size: 16, color: bands.map(b => b.id === id ? C.teal : C.neutral), symbol: 'triangle-up' }, customdata: bands.map(b => b.id), hovertemplate: 'Select Zipf %{customdata}<extra></extra>' }], { xaxis: { title: { text: 'Zipf word frequency' }, range: [1, 8], tickvals: [1, 2, 3, 4, 5, 6, 7, 8] }, yaxis: { title: { text: 'Word errors (%)' }, range: [0, 80] }, shapes: bands.map(b => ({ type: 'rect', xref: 'x', yref: 'paper', x0: b.lo, x1: b.hi, y0: 0, y1: 1, fillcolor: b.id === id ? 'rgba(147,188,178,.16)' : 'rgba(147,188,178,.035)', line: { color: C.grid, width: .5 }, layer: 'below' })), annotations: [{ x: 1.25, y: y[0], text: 'Rare words', showarrow: true, ax: 65, ay: -12, font: { color: C.ink, size: 12 } }, { x: 7.25, y: y[f.length - 2], text: 'Common words', showarrow: true, ax: -65, ay: -40, font: { color: C.ink, size: 12 } }] }), plot('density-plot', [{ type: 'bar', x: r.map(x => x.density_band), y: v, marker: { color: r.map((x, i) => i === r.length - 1 ? C.teal : C.neutral) }, text: v.map(x => x === null ? '—' : x.toFixed(1) + '%'), textposition: 'outside', cliponaxis: false, customdata: r.map(x => [integer(x.n), x.rate === '' ? 'No observations' : pct(x.ci_low) + '–' + pct(x.ci_high)]), hovertemplate: '%{x} neighbours<br>%{y:.1f}% error<br>%{customdata[0]} tokens<br>95% CI %{customdata[1]}<extra></extra>' }], { xaxis: { type: 'category', title: { text: 'One-sound-away neighbours' } }, yaxis: { range: [0, max * 1.12], ticksuffix: '%' }, margin: { l: 38, r: 12, t: 15, b: 54 } })]); onPlot('word-plot', e => { const p = e.points[0], b = p.curveNumber === 1 ? bands.find(b => b.id === p.customdata) : bands.find(b => p.x >= b.lo && p.x < b.hi); if (b)
        render(b.id).catch(fail); }); const available = r.filter(x => x.rate !== ''); set('density-note', pct(available[0].rate) + ' at the lowest observed neighbour band; ' + pct(available.at(-1).rate) + ' at 21+. Raw conditional rates; shared scale.' + (r.some(x => x.rate === '') ? ' No observations in the empty bin.' : '')); }
    await render(selected);
    const terms = [['log_density', 'Neighbour count'], ['log_more_frequent_neighbours', 'More common neighbours'], ['n_variants', 'Pronunciation variants'], ['one_homophone_combined', 'One homophone vs none']], rows = terms.map(([k]) => D.odds.find(r => r.term === k));
    await plot('adjusted-plot', [intervalTrace(rows, terms.map(x => x[1]), 'odds_ratio', 'ci_low', 'ci_high', rows.map(r => N(r.ci_low) > 1 ? C.teal : C.neutral))], { xaxis: { type: 'log', title: { text: 'Adjusted odds ratio' }, tickvals: [.7, .8, 1, 1.2, 1.5] }, yaxis: { autorange: 'reversed', showgrid: false }, shapes: [{ type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: { color: C.muted, dash: 'dot' } }], annotations: rows.map((r, i) => ({ x: Math.log10(N(r.odds_ratio)), y: terms[i][1], text: N(r.odds_ratio).toFixed(2), showarrow: false, yshift: 13, font: { color: C.ink, size: 11 } })) });
}
async function generalize() { const order = Object.keys(deltaNames); const traces = ['speaker', 'word_type'].map((g, i) => { const rows = order.map(k => D.deltas.find(r => r.grouping === g && r.model === 'boosting' && r.comparison === k)); const t = intervalTrace(rows, order.map((k, j) => j + (i ? 0.13 : -0.13)), 'delta_log_loss', 'ci_low', 'ci_high', i ? C.teal : C.blue); return { ...t, name: i ? 'Unseen words' : 'Unseen speakers', marker: { ...t.marker, symbol: i ? 'diamond' : 'circle' }, hovertemplate: '%{x:.5f} log-loss gain<br>95% CI %{customdata[0]:.5f} to %{customdata[1]:.5f}<extra>' + (i ? 'Unseen words' : 'Unseen speakers') + '</extra>' }; }); await plot('generalize-plot', traces, { showlegend: true, legend: { orientation: 'h', y: 1.12 }, xaxis: { title: { text: 'Held-out log-loss reduction' }, zeroline: true }, yaxis: { tickvals: order.map((_, i) => i), ticktext: order.map(k => deltaNames[k]), autorange: 'reversed', showgrid: false }, margin: { l: 15, r: 20, t: 42, b: 48 } }); set('generalize-note', 'Both representations help on unseen words, but neither shows a detectable extra gain after the other is included. Word-type intervals resample word types, not speakers.'); }
async function sounds() { const list = D.same, root = $('sound-content'); let index = 0; const specimen = node('div', undefined, 'specimen'), pair = node('div', undefined, 'specimen-pair'), pron = node('div', undefined, 'shared-pronunciation'), nav = node('div', undefined, 'example-nav'), prev = node('button', '← Previous'), next = node('button', 'Next →'), count = node('span', undefined, 'caption'); prev.type = next.type = 'button'; nav.append(prev, count, next); specimen.append(pair, pron, nav); root.replaceChildren(specimen); function render() { const r = list[index]; pair.replaceChildren(...[['Reference', r.ref_word], ['Whisper', r.hyp_word]].map(([l, w]) => { const b = node('div'); b.append(node('span', l, 'eyebrow'), node('strong', w)); return b; })); pron.textContent = r.pronunciation.split(' ').join(' · '); count.textContent = integer(r.count) + ' substitutions · ' + (index + 1) + '/' + list.length; prev.disabled = index === 0; next.disabled = index === list.length - 1; } prev.onclick = () => { index = Math.max(0, index - 1); render(); }; next.onclick = () => { index = Math.min(list.length - 1, index + 1); render(); }; render(); const r = D.distance, total = r.reduce((s, x) => s + N(x.count), 0); await plot('distance-plot', r.map((x, i) => ({ type: 'bar', orientation: 'h', x: [100 * N(x.share)], y: [''], name: x.category, marker: { color: [C.teal, C.blue, C.neutral][i] }, text: [pct(x.share)], textposition: 'inside', insidetextfont: { color: '#121619', size: 12 }, customdata: [[integer(x.count), pct(x.ci_low), pct(x.ci_high)]], hovertemplate: '%{fullData.name}<br>%{x:.1f}% · %{customdata[0]} substitutions<br>95% CI %{customdata[1]}–%{customdata[2]}<extra></extra>' })), { barmode: 'stack', showlegend: false, annotations: r.map((x, i) => ({ xref: 'x', yref: 'paper', x: 100 * (r.slice(0, i).reduce((s, d) => s + N(d.share), 0) + N(x.share) / 2), y: 0, text: ['Identical', 'One phone', '2+ phones'][i], showarrow: false, yshift: -14, xanchor: i === 0 ? 'left' : 'center', font: { size: 11, color: C.muted } })), xaxis: { range: [0, 100], visible: false }, yaxis: { visible: false }, margin: { l: 0, r: 0, t: 10, b: 55 } }); set('sound-note', integer(total) + ' substitutions with pronunciations on both sides. Identical dictionary pronunciation does not establish acoustic correctness.'); const props = [['keep_manner', 'Same manner'], ['keep_place', 'Same place'], ['keep_voicing', 'Same voicing'], ['differ_only_voicing', 'Only voicing differs']], rows = props.map(([k]) => D.similarity.find(r => r.property === k)), v = rows.at(-1); set('consonant-title', pct(v.observed) + ' differ only in voicing.'); set('consonant-note', 'Against ' + pct(v.chance) + ' under the saved chance model; for example P and B share place and manner.'); const labels = props.map(x => x[1]), traces = []; for (let i = 0; i < rows.length; i++)
    traces.push({ type: 'scatter', mode: 'lines', x: [100 * N(rows[i].chance), 100 * N(rows[i].observed)], y: [labels[i], labels[i]], line: { color: C.neutral, width: 2 }, hoverinfo: 'skip' }); for (const [key, color, symbol] of [['chance', C.neutral, 'circle-open'], ['observed', C.teal, 'circle']])
    traces.push({ type: 'scatter', mode: 'markers+text', name: key, x: rows.map(r => 100 * N(r[key])), y: labels, text: rows.map(r => pct(r[key])), textposition: key === 'chance' ? 'bottom center' : 'top center', textfont: { size: 11, color }, marker: { color, symbol, size: 9 }, hovertemplate: '%{y}: %{x:.1f}% ' + key + '<extra></extra>' }); await plot('sound-chart', traces, { xaxis: { range: [0, 60], ticksuffix: '%' }, yaxis: { autorange: 'reversed', showgrid: false }, margin: { l: 10, r: 20, t: 15, b: 35 } }); }
// Source labels match the combined Q1/Q3 export exactly.
const predictionRows = [['Guess the training median', 'Median guess', 'Baseline', C.neutral], ['Correct transcript: length and word rarity', 'Reference: text', 'Correct transcript', C.blue], ['+ share of words missing from the dictionary', '+ Dictionary coverage', 'Correct transcript', C.blue], ['+ phonetic features (sounds, sound pairs, clusters)', '+ Phonetics', 'Correct transcript', C.blue], ["Whisper's confidence and clip length only (no reference)", 'Confidence + duration', 'No reference', C.teal], ["Whisper's output text, confidence and clip length (no reference)", '+ Output text', 'No reference', C.teal], ["Whisper's output plus the correct-transcript features", 'Both sources', 'Research benchmark', C.violet]];
async function prediction() { const rows = predictionRows.map(([key, label, group, color]) => ({ ...D.summary.find(r => r.predictor.trim() === key), label, group, color, key })), labels = rows.map(r => r.label), vals = rows.map(r => 100 * N(r.mae)), lo = rows.map(r => 100 * N(r.ci_low)), hi = rows.map(r => 100 * N(r.ci_high)); set('prediction-key', pct(1 - N(rows[5].mae) / N(rows[0].mae))); let selected = 5; options('prediction-choice', rows.map((r, i) => [String(i), r.label]), v => select(N(v)).catch(fail)); async function select(i) { selected = i; $('prediction-choice').value = String(i); const r = rows[i]; set('prediction-detail', r.group + ' · ' + r.key + ' · ' + pp(r.mae, 3) + ' pp MAE.'); const traces = []; for (const ids of [[1, 2, 3], [4, 5]])
    traces.push({ type: 'scatter', mode: 'lines', x: ids.map(j => vals[j]), y: ids.map(j => labels[j]), line: { color: rows[ids[0]].color, width: 1.5 }, hoverinfo: 'skip' }); traces.push({ type: 'scatter', mode: 'markers+text', x: vals, y: labels, customdata: rows.map((x, j) => [j, lo[j], hi[j], x.group]), marker: { color: rows.map(x => x.color), size: rows.map((_, j) => j === selected ? 13 : 8), line: { color: C.ink, width: rows.map((_, j) => j === selected ? 1.5 : 0) } }, error_x: errorBars(vals, lo, hi), text: vals.map(v => v.toFixed(2)), textposition: 'top center', textfont: { size: 11, color: C.ink }, hovertemplate: '%{y}<br>%{x:.3f} pp MAE<br>95% CI %{customdata[1]:.3f}–%{customdata[2]:.3f}<br>%{customdata[3]}<extra></extra>' }); await plot('prediction-plot', traces, { xaxis: { title: { text: 'MAE (pp)' }, range: [Math.floor(Math.min(...lo)) - 0.2, Math.ceil(Math.max(...hi)) + .2] }, yaxis: { categoryorder: 'array', categoryarray: labels, autorange: 'reversed', showgrid: false }, margin: { l: 10, r: 18, t: 25, b: 45 } }); onPlot('prediction-plot', e => { const i = e.points[0].customdata?.[0]; if (Number.isInteger(i))
    select(i).catch(fail); }); } await select(5); const q1 = D.evaluation.find(r => r.status === 'primary_independent'), q3 = D.testComparisons.find(r => r.model === 'hist_gradient_boosting' && r.first === 'reference_text' && r.second === 'hypothesis_all'), r = [q1, q3], pairedLabels = ['Add phonetics', 'Reference-free vs reference']; await plot('paired-plot', [intervalTrace(r, pairedLabels, 'delta_mae', 'delta_ci_low', 'delta_ci_high', [C.neutral, C.teal], 100)], { xaxis: { title: { text: 'Paired reduction in MAE (pp)' }, zeroline: true, zerolinewidth: 1.5 }, yaxis: { autorange: 'reversed', showgrid: false }, margin: { l: 8, r: 18, t: 10, b: 50 }, annotations: r.map((x, i) => ({ x: 100 * N(x.delta_mae), y: pairedLabels[i], text: pp(x.delta_mae, 3), showarrow: false, yshift: 15, font: { color: C.ink, size: 11 } })) }); set('prediction-note', '95% speaker-bootstrap intervals. Reference-free gain: ' + pp(q3.delta_mae) + ' pp (p = ' + N(q3.p_value).toFixed(4) + '); phonetic increment p = ' + N(q1.p_value).toFixed(3) + '.'); }
function review() {
    const keys = ['random', 'reference_text', 'confidence_only', 'hypothesis_all'], labels = ['Random (expected)', 'Reference features', 'Confidence + duration', 'Full reference-free'], rows = keys.map(k => D.practical.find(r => r.model === 'hist_gradient_boosting' && r.config === k)), random = N(rows[3].triage_random_expected), values = rows.map((r, i) => i === 0 ? random : N(r.triage_precision_top10)), root = $('review-methods');
    let active = 3;
    const buttons = [];
    for (let i = 0; i < keys.length; i++) {
        const b = node('button', undefined, 'review-method'), line = node('span', undefined, 'label-line'), track = node('div', undefined, 'track'), fill = node('div', undefined, 'fill');
        line.append(node('span', labels[i]), node('strong', pct(values[i])));
        fill.style.width = pct(values[i], 4);
        track.append(fill);
        b.type = 'button';
        b.append(line, track);
        b.onclick = () => select(i);
        buttons.push(b);
    }
    root.replaceChildren(...buttons);
    set('review-summary', 'Reference-based ranking is a research benchmark; it requires a correct transcript.');
    const data = D.clipData, targetCount = Math.ceil(.1 * data.length), target = new Set([...data].sort((a, b) => b[2] - a[2]).slice(0, targetCount).map(r => r[0])), columns = { reference_text: 3, confidence_only: 8, hypothesis_all: 4 };
    function budget() { const v = N($('review-budget').value), k = Math.ceil(v * data.length / 100); set('budget-value', v + '%'); const strip = $('budget-strip'); strip.replaceChildren(); if (active === 0) {
        set('budget-summary', 'Random expectation: ' + pct(targetCount / data.length) + ' precision; ' + pct(k / data.length) + ' recall.');
        return;
    } const rank = [...data].sort((a, b) => b[columns[keys[active]]] - a[columns[keys[active]]]), hits = rank.slice(0, k).filter(r => target.has(r[0])).length; const n = 100; for (let i = 0; i < n; i++) {
        const chunk = rank.slice(Math.floor(i * rank.length / n), Math.floor((i + 1) * rank.length / n)), chosen = chunk.filter((_, j) => Math.floor(i * rank.length / n) + j < k), el = node('span', undefined, chosen.length ? 'selected' : '');
        if (chosen.length) {
            const share = chosen.filter(r => target.has(r[0])).length / chosen.length;
            el.style.background = `linear-gradient(to top, ${C.teal} ${share * 100}%, ${C.neutral} ${share * 100}%)`;
        }
        strip.append(el);
    } set('budget-summary', integer(k) + ' reviewed · ' + integer(hits) + ' true worst-decile clips found · ' + pct(hits / k) + ' precision · ' + pct(hits / targetCount) + ' recall.'); }
    function select(i) { active = i; buttons.forEach((b, j) => b.setAttribute('aria-pressed', String(j === i))); const info = node('div'), grid = node('div', undefined, 'review-grid'); info.append(node('h3', labels[i]), node('p', i === 0 ? 'Expected under random selection.' : '95% CI ' + pct(rows[i].triage_ci_low) + '–' + pct(rows[i].triage_ci_high), 'caption')); grid.setAttribute('aria-hidden', 'true'); for (let j = 0; j < 100; j++)
        grid.append(node('div', undefined, 'review-cell' + (j < Math.round(values[i] * 100) ? ' hit' : ''))); $('review-detail').replaceChildren(info, grid, node('p', '100 illustrative flagged clips', 'caption')); budget(); }
    $('review-budget').addEventListener('input', budget);
    select(3);
}
async function cross() {
    const models = D.wer, root = $('word-overlap');
    const labels = MODELS.map(modelLabel), v = MODELS.map(m => 100 * N(models.find(r => r.model === m).corpus_wer)), lo = MODELS.map(m => 100 * N(models.find(r => r.model === m).corpus_wer_ci_low)), hi = MODELS.map(m => 100 * N(models.find(r => r.model === m).corpus_wer_ci_high));
    const pairs = ['tiny.en|base.en', 'base.en|small.en', 'tiny.en|small.en'];
    let pairSelector, anchor = 'small.en';
    async function render(pair) {
        activePair = pair;
        const [a, b] = pair.split('|'), r = D.agreement.find(x => x.model_a === a && x.model_b === b), red = D.reduction.find(x => x.from_model === a && x.to_model === b), word = D.wordOverlap.find(x => x.given_wrong === a && x.then_wrong === b);
        const nameA = modelLabel(a), nameB = modelLabel(b);
        stats('cross-key', [['Relative corpus WER reduction', pct(red.relative_wer_reduction)], ['Speakers improving', red.speakers_improved + ' / ' + red.speakers]]);
        const meter = node('div', undefined, 'meter-track'), fill = node('div', undefined, 'meter-fill');
        fill.style.width = pct(r.worst10_overlap, 3);
        const chance = node('div', undefined, 'meter-chance'), chanceLabel = node('span', pct(r.worst10_overlap_chance, 0) + ' chance', 'meter-label');
        chance.style.left = chanceLabel.style.left = pct(r.worst10_overlap_chance, 3);
        meter.append(fill, chance, chanceLabel);
        $('overlap-meter').replaceChildren(node('h3', pct(r.worst10_overlap) + ' of worst-decile clips overlap'), meter);
        set('cross-note', 'Same ' + integer(models[0].clips) + ' recordings / ' + integer(models[0].speakers) + ' speakers. Clip rank correlation ' + N(r.clip_spearman).toFixed(2) + '.');
        function bar(label, value, conditional = false) { const row = node('div', undefined, 'comparison-row' + (conditional ? ' conditional' : '')), line = node('div', undefined, 'label-line'), track = node('div', undefined, 'track'), fill = node('div', undefined, 'fill'); line.append(node('span', label), node('strong', pct(value))); fill.style.width = pct(value, 4); track.append(fill); row.append(line, track); return row; }
        root.replaceChildren(node('div', N(word.lift).toFixed(1) + '×', 'headline-number'), node('h3', nameB + ' is more likely to miss a word ' + nameA + ' missed.'), bar(nameB + ' overall', word.p_b_wrong), bar('Given ' + nameA + ' missed it', word.p_b_wrong_given_a_wrong, true), node('p', 'Conditional rate: 95% CI ' + pct(word.ci_low) + '–' + pct(word.ci_high) + '. ' + integer(D.crossFrequency.filter(x => x.model === a).reduce((sum, x) => sum + N(x.n), 0)) + ' matched alphabetic reference-word occurrences; substitutions/deletions only.', 'caption'));
        const traces = [{ type: 'scatter', mode: 'lines+markers+text', x: [0, 1, 2], y: v, text: v.map(x => x.toFixed(1) + '%'), textposition: 'top center', textfont: { color: C.ink, size: 13 }, line: { color: C.neutral, width: 1.5 }, marker: { size: MODELS.map(m => [a, b].includes(m) ? 12 : 7), color: MODELS.map(m => [a, b].includes(m) ? C.teal : C.neutral) }, error_y: errorBars(v, lo, hi), customdata: MODELS, hovertemplate: '%{customdata}<br>Corpus WER %{y:.2f}%<extra></extra>' }];
        await plot('cross-plot', traces, { xaxis: { tickvals: [0, 1, 2], ticktext: labels, range: [-.35, 2.35], showgrid: false }, yaxis: { range: [0, Math.max(...hi) * 1.22], ticksuffix: '%', title: { text: 'Corpus WER' } }, margin: { l: 45, r: 10, t: 22, b: 38 } });
        onPlot('cross-plot', e => { const p = e.points[0].customdata; if (MODELS.includes(p)) {
            const other = p === anchor ? (p === a ? b : a) : anchor;
            anchor = p;
            const k = [p, other].sort((x, y) => MODELS.indexOf(x) - MODELS.indexOf(y)).join('|');
            if (pairs.includes(k))
                pairSelector.select(k);
        } });
        await crossFrequency(pair);
        if (refreshPersistence && $('persistence-detail').open)
            await refreshPersistence();
    }
    pairSelector = tabs('cross-views', render, 'base.en|small.en');
    await pairSelector.start();
}
async function crossFrequency(pair) { const selected = pair.split('|'), r = D.crossFrequency.filter(x => x.label !== 'OOV'), traces = MODELS.map((m, i) => { const a = r.filter(x => x.model === m).sort((a, b) => N(a.lo) - N(b.lo)); return { type: 'scatter', mode: 'lines+markers', x: a.map(x => N(x.lo) + .5), y: a.map(x => 100 * N(x.rate)), name: modelLabel(m), marker: { color: colors[i], size: 6, symbol: ['circle', 'square', 'diamond'][i] }, line: { color: colors[i], width: selected.includes(m) ? 2.5 : 1.4, dash: ['solid', 'dash', 'dot'][i] }, opacity: selected.includes(m) ? 1 : .65, customdata: a.map(x => [integer(x.n), pct(x.ci_low), pct(x.ci_high)]), hovertemplate: '%{y:.1f}% error<br>%{customdata[0]} tokens<br>95% CI %{customdata[1]}–%{customdata[2]}<extra>' + modelLabel(m) + '</extra>' }; }); await plot('cross-frequency', traces, { xaxis: { title: { text: 'Zipf frequency' }, range: [1, 8.5], tickvals: [1, 2, 3, 4, 5, 6, 7, 8] }, yaxis: { range: [0, 100], ticksuffix: '%' }, annotations: traces.map((t, i) => ({ x: t.x[0], y: t.y[0], text: t.name, showarrow: false, xshift: 24, yshift: 8, font: { color: colors[i], size: 12 } })), margin: { l: 45, r: 18, t: 16, b: 45 } }); const rare = D.crossFrequency.filter(x => x.label === 'OOV'); set('cross-frequency-note', 'Substituted/deleted reference words. Frequency-list OOV shown separately: ' + rare.map(x => modelLabel(x.model) + ' ' + pct(x.rate)).join(' · ') + '.'); const terms = [['zipf', 'Word frequency'], ['log_density', 'Neighbour count'], ['log_more_frequent_neighbours', 'More common neighbours'], ['n_variants', 'Pronunciation variants']], odds = MODELS.map((m, i) => { const rows = terms.map(([term]) => D.crossOdds.find(r => r.model === m && r.term === term)), t = intervalTrace(rows, terms.map((_, j) => j + (i - 1) * .19), 'odds_ratio', 'ci_low', 'ci_high', colors[i]); return { ...t, name: modelLabel(m), marker: { ...t.marker, symbol: ['circle', 'square', 'diamond'][i], size: 7 }, opacity: selected.includes(m) ? 1 : .6, hovertemplate: 'OR %{x:.3f}<br>95% CI %{customdata[0]:.3f}–%{customdata[1]:.3f}<extra>' + modelLabel(m) + '</extra>' }; }); await plot('cross-odds', odds, { xaxis: { type: 'log', title: { text: 'Adjusted odds ratio' }, tickvals: [.25, .5, 1, 1.5, 2] }, yaxis: { tickvals: terms.map((_, i) => i), ticktext: terms.map(x => x[1]), autorange: 'reversed', showgrid: false }, shapes: [{ type: 'line', x0: 1, x1: 1, yref: 'paper', y0: 0, y1: 1, line: { color: C.muted, dash: 'dot' } }], showlegend: true, legend: { orientation: 'h', y: 1.17 }, margin: { l: 10, r: 12, t: 40, b: 48 } }); }
function persistentWords() { const rows = D.persistentWords, all = rows.filter(r => N(r.wrong_for_all_three) === N(r.occurrences)), selected = [...all, ...rows.filter(r => !all.includes(r)).slice(0, 4)].slice(0, 7); $('persistent-words').replaceChildren(...selected.map(r => { const e = node('div'), line = node('div', undefined, 'label-line'), track = node('div', undefined, 'word-rate-track'), fill = node('div', undefined, 'word-rate-fill'); line.append(node('strong', r.word), node('span', integer(r.wrong_for_all_three) + ' / ' + integer(r.occurrences))); fill.style.width = pct(r.share_wrong_for_all_three, 4); track.append(fill); e.append(line, track); return e; })); set('persistent-summary', 'The same reference word can be missed by every model. These selected words compare shared-error counts with their total occurrences.'); }
// Binned clip views preserve every observation; speaker means stay individual.
function densityTrace(points) {
    const limit = stretch(Math.max(.1, ...points.flatMap(r => [r.a, r.b])) * 1.05), bins = 30, z = Array.from({ length: bins }, () => Array(bins).fill(0));
    for (const p of points) {
        const i = Math.min(bins - 1, Math.floor(stretch(p.a) / limit * bins)), j = Math.min(bins - 1, Math.floor(stretch(p.b) / limit * bins));
        z[j][i]++;
    }
    const centers = Array.from({ length: bins }, (_, i) => (i + .5) * limit / bins), max = Math.max(...z.flat());
    const ticks = [1, 5, 10, 50, 100, 500, 1000, 2000].filter(n => n <= max);
    const bounds = i => pct(Math.expm1(i * limit / bins), 1) + '–' + pct(Math.expm1((i + 1) * limit / bins), 1);
    return { type: 'heatmap', x: centers, y: centers, z: z.map(r => r.map(v => v ? Math.log1p(v) : null)), customdata: z.map((row, j) => row.map((v, i) => [v, bounds(i), bounds(j)])), colorscale: [[0, '#344b4a'], [1, C.teal]], colorbar: { title: { text: 'Clips' }, tickvals: ticks.map(v => Math.log1p(v)), ticktext: ticks.map(String), thickness: 11 }, hoverongaps: false, hovertemplate: '%{customdata[0]} recordings<br>x: %{customdata[1]}<br>y: %{customdata[2]}<extra></extra>' };
}
async function init() {
    const story = document.body.dataset.page === 'story';
    const keys = story ? Object.keys(files) : ['deltas', 'testMetrics', 'cvMetrics', 'wer', 'agreement'];
    await Promise.all(keys.map(async (k) => { D[k] = await read(files[k]); }));
    if (story) {
        const readJSON = async (path) => { const r = await fetch(path, { cache: 'no-cache' }); if (!r.ok)
            throw Error(path + ': HTTP ' + r.status); return r.json(); };
        [D.cases, D.clipData] = await Promise.all(['cases.json', 'clip_diagnostics.json'].map(readJSON));
        stats('hero-stats', [['Development clips', integer(D.devData[0].clips)], ['Alphabetic reference words', integer(D.frequency.reduce((s, r) => s + N(r.n), 0))], ['Independent clips', integer(D.testData[0].clips)]]);
        lazy('family-detail', families);
        lazy('generalize-detail', generalize);
        lazy('matrix-detail', () => confusionMatrix($('matrix-root')));
        lazy('wordexamples-detail-panel', wordexamples);
        lazy('diagnostic-detail', diagnostic);
        lazy('persistence-detail', persistence);
        await Promise.all([cases(), dataset(), hypothesis(), word(), sounds(), prediction(), cross()]);
        review();
        persistentWords();
    }
    else
        await lab();
    if (!$('release-status').classList.contains('error'))
        set('release-status', 'Saved result tables loaded');
}
init().catch(fail);
