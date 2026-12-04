"""Read-only WER analysis: static PNG/SVG, CSV tables and offline Plotly reports.

Development is the default. Evaluation requires explicit opt-in. Never fits
features or estimators, and never loads serialized models.
"""
import argparse
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

from features import (prepare_dataset, transform_features, TEXT_FIXED, TEXT_LEARNED,
                      COVERAGE, STRUCTURE, UNIGRAMS, DIVERSITY)
from experiments import sha256, read_json, select_models, require_disjoint

KEY = ['model', 'feature_config']
IDS = ['audio_id', 'speaker_id']
METRICS = ['mae', 'rmse', 'r2', 'speaker_macro_mae']
COLORS = ['#176B87', '#B85C38', '#477A59', '#7957A8', '#687587', '#C18A25']
LENGTH_EDGES = [0, 5, 10, 20, 40, np.inf]
WER_EDGES = [-np.inf, 0, .1, .25, .5, 1, np.inf]
LENGTH_LABELS = ['1–5', '6–10', '11–20', '21–40', '41+']
WER_LABELS = ['0', '(0, 0.10]', '(0.10, 0.25]', '(0.25, 0.50]', '(0.50, 1]', '>1']
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.titleweight': 'bold',
                     'figure.dpi': 120, 'savefig.dpi': 200,
                     'axes.grid': False, 'svg.fonttype': 'none',
                     'svg.hashsalt': 'cs506-visualize-v1'})


def read_csv(path, required=()):
    df = pd.read_csv(path, dtype={c: str for c in IDS}, float_precision='round_trip')
    if df.empty or set(required) - set(df.columns):
        raise ValueError(f'Empty or invalid schema: {path}')
    return df


def label(pair):
    return ' / '.join(pair)


def pairs(frame):
    return list(frame[KEY].itertuples(index=False, name=None))


def pair_rows(frame, pair):
    return frame[(frame.model == pair[0]) & (frame.feature_config == pair[1])]


def wer_summary(values):
    w = pd.Series(values, dtype=float)
    if w.empty or not np.isfinite(w).all() or (w < 0).any():
        raise ValueError('Invalid WER')
    return {'clips': len(w), 'mean_wer': w.mean(), 'median_wer': w.median(),
            'p90_wer': w.quantile(.9), 'p95_wer': w.quantile(.95),
            'p99_wer': w.quantile(.99), 'max_wer': w.max(),
            'zero_wer_clips': int((w == 0).sum()), 'above_one_clips': int((w > 1).sum()),
            'above_one_fraction': (w > 1).mean()}


def bin_summary(frame, column, edges, names):
    """All observations, including WER > 1, enter exactly one bin."""
    group = pd.cut(frame[column], edges, labels=names, include_lowest=True)
    if group.isna().any():
        raise ValueError(f'Unbinned values: {column}')
    work = frame.assign(bin=group, squared_error=frame.absolute_error**2,
                        residual=frame.actual_wer-frame.predicted_wer)
    out = work.groupby('bin', observed=False).agg(
        n_clips=('audio_id', 'size'), n_speakers=('speaker_id', 'nunique'),
        mae=('absolute_error', 'mean'), mse=('squared_error', 'mean'),
        mean_residual=('residual', 'mean'), mean_actual=('actual_wer', 'mean'),
        mean_predicted=('predicted_wer', 'mean')).reset_index()
    out['rmse'] = np.sqrt(out.pop('mse'))
    return out


def validate_ids(frame):
    if frame.empty or frame[IDS].isna().any().any() or frame.audio_id.duplicated().any():
        raise ValueError('Invalid or duplicate clip IDs')


def source_rows(path, ids, record, smoke):
    """Verify bytes and select only the declared split before feature analysis."""
    if sha256(path) != record['sha256']:
        raise ValueError(f'Dataset hash mismatch: {path}')
    validate_ids(ids)
    frame = pd.read_csv(path, keep_default_na=False, dtype={c: str for c in IDS},
                        float_precision='round_trip')
    validate_ids(frame)
    if not smoke and len(frame) != len(ids):
        raise ValueError('Production source does not match declared IDs')
    frame = ids[IDS].merge(frame, on=IDS, how='left', validate='one_to_one', indicator=True)
    if not frame['_merge'].eq('both').all():
        raise ValueError('Source IDs do not match experiment IDs')
    frame = frame.drop(columns='_merge').sort_values('audio_id').reset_index(drop=True)
    frame['wer'] = pd.to_numeric(frame.wer, errors='raise')
    if len(frame) != record['clips'] or frame.speaker_id.nunique() != record['speakers']:
        raise ValueError('Dataset counts differ from manifest')
    wer_summary(frame.wer)
    return frame


def check_run(directory):
    run = read_json(directory/'run_config.json')
    selected = read_json(directory/'selected_models.json')
    if run['schema_version'] != 1 or run['smoke'] != selected['smoke']:
        raise ValueError('Unsupported or inconsistent experiment manifest')
    if not run['smoke'] and run['training_data']['split'] != 'train-other-500':
        raise ValueError('Unexpected development split')
    for key, name in [('run_config_sha256', 'run_config.json'), ('cv_summary_sha256', 'cv_summary.csv')]:
        if selected[key] != sha256(directory/name):
            raise ValueError(f'Development artifact hash mismatch: {name}')
    summary = read_csv(directory/'cv_summary.csv', KEY+METRICS+['stage'])
    expected = select_models(summary)
    for key in ('primary_family', 'best_predictive_model', 'final_pairs'):
        if selected[key] != expected[key]:
            raise ValueError('Selection differs from development metrics')
    return run, selected, summary


def check_evaluation(directory, run, selected):
    done = read_json(directory/'evaluation_complete.json')
    fitted = read_json(directory/'fitted_models.json')
    if (done['smoke'] != run['smoke'] or fitted['smoke'] != run['smoke'] or
            not done['selection_unchanged'] or
            done['fitted_models_sha256'] != sha256(directory/'fitted_models.json') or
            fitted['selection_sha256'] != sha256(directory/'selected_models.json')):
        raise ValueError('Evaluation manifest mismatch')
    expected = [tuple(p) for p in selected['final_pairs']]
    if [(m['model'], m['feature_config']) for m in fitted['models']] != expected:
        raise ValueError('Frozen model list mismatch')
    record = done['test_data']
    if record['split'] != ('preliminary_holdout' if run['smoke'] else 'test-other'):
        raise ValueError('Unexpected evaluation split')
    if (record['sha256'] == run['training_data']['sha256']) != run['smoke']:
        raise ValueError('Evaluation source separation mismatch')
    summary = read_csv(directory/'test_metrics.csv', KEY+METRICS)
    if set(pairs(summary)) != set(expected) or len(summary) != len(expected) or done['n_models'] != len(expected):
        raise ValueError('Evaluation metrics differ from frozen model list')
    return record, summary


class Report:
    def __init__(self, path, heading, smoke):
        self.path = path
        path.mkdir(parents=True, exist_ok=False)
        self.heading = heading
        self.smoke = smoke
        self.stamp = 'PRELIMINARY SMOKE — NOT FINAL RESULTS' if smoke else heading
        self.sections = []
        self.notes = []
        self.figures = []
        self.tables = []

    def table(self, name, df, show=False):
        df.to_csv(self.path/f'{name}.csv', index=False)
        self.tables.append(name)
        if show:
            self.sections.append(f'<h3>{html.escape(name.replace("_", " ").title())}</h3>' +
                                 df.to_html(index=False, escape=True, float_format=lambda x: f'{x:.5g}', border=0))

    def note(self, text):
        self.notes.append(text)
        self.sections.append(f'<p class="note">{html.escape(text)}</p>')

    def plot(self, name, fig, interactive, title, note=''):
        fig.suptitle(title, fontsize=13, fontweight='bold')
        fig.text(.01, .012, self.stamp, fontsize=8, color='#59636E')
        fig.tight_layout(rect=(0, .035, 1, .94))
        for suffix in ('png', 'svg'):
            meta = {'Date': None} if suffix == 'svg' else {'Software': 'CS506 visualize.py'}
            fig.savefig(self.path/f'{name}.{suffix}', bbox_inches='tight', metadata=meta)
        plt.close(fig)
        interactive.update_layout(template='plotly_white', title=title, colorway=COLORS,
                                  margin=dict(l=70, r=35, t=100 if interactive.layout.updatemenus else 65, b=65),
                                  font=dict(size=12), height=max(410, interactive.layout.height or 0))
        if interactive.layout.updatemenus:
            interactive.update_layout(updatemenus=[dict(menu.to_plotly_json(), x=0, y=1.13, xanchor='left', yanchor='top') for menu in interactive.layout.updatemenus])
        self.sections.append(interactive)
        self.figures.append(name)
        if note:
            self.note(note)

    def html(self):
        blocks = []
        first = True
        for section in self.sections:
            if isinstance(section, str):
                blocks.append(section)
            else:
                blocks.append(section.to_html(full_html=False, include_plotlyjs=True if first else False,
                                              config={'responsive': True, 'displaylogo': False},
                                              div_id=f'plot-{len(blocks)}'))
                first = False
        page = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">'
                '<title>CS506 WER results</title><style>body{font:15px system-ui;max-width:1250px;margin:32px auto;padding:0 20px;color:#23303d}'
                'h1,h2{color:#16455a} .note{color:#435363;background:#f2f5f7;padding:12px} '
                '.banner{font-weight:bold;border:2px solid #657683;padding:12px} table{border-collapse:collapse;display:block;overflow:auto;font-size:13px}'
                'td,th{padding:6px 10px;border-bottom:1px solid #dce3e8;text-align:left}</style>'
                f'<h1>{html.escape(self.heading)}</h1><p class="banner">{html.escape(self.stamp)}</p>' + ''.join(blocks) + '</html>')
        (self.path/'dashboard.html').write_text(page, encoding='utf-8')
        (self.path/'manifest.json').write_text(json.dumps({'smoke': self.smoke, 'heading': self.heading,
            'figures': self.figures, 'tables': self.tables, 'notes': self.notes,
            'plotly': plotly.__version__, 'matplotlib': matplotlib.__version__, 'pandas': pd.__version__,
            'numpy': np.__version__}, indent=2), encoding='utf-8')


def histogram(report, name, columns, title, xlabel, log_y=False):
    """Exact full-data histogram counts, shared linear bins per panel."""
    fig, axes = plt.subplots(len(columns), 1, figsize=(8, 3.1*len(columns)), squeeze=False)
    interactive = make_subplots(rows=len(columns), cols=1, subplot_titles=list(columns))
    tables = []
    for i, (col, values) in enumerate(columns.items()):
        vals = pd.Series(values).dropna().to_numpy(dtype=float)
        if not len(vals):
            continue
        counts, edges = np.histogram(vals, bins=40)
        widths = np.diff(edges)
        ax = axes[i, 0]
        ax.bar(edges[:-1], counts, width=widths, align='edge', color=COLORS[0])
        ax.set(xlabel=xlabel if len(columns)==1 else col, ylabel='Count', title=col)
        if log_y:
            ax.set_yscale('symlog', linthresh=1)
        interactive.add_trace(go.Bar(x=(edges[:-1]+edges[1:])/2, y=counts, width=widths,
            customdata=np.column_stack([edges[:-1], edges[1:]]), name=col,
            hovertemplate='Bin %{customdata[0]:.4g} to %{customdata[1]:.4g}<br>Count %{y}<extra></extra>'), row=i+1,col=1)
        interactive.update_xaxes(title_text=xlabel if len(columns)==1 else col, row=i+1,col=1)
        interactive.update_yaxes(title_text='Count', type='log' if log_y else 'linear', row=i+1,col=1)
        tables.append(pd.DataFrame({'variable': col, 'left': edges[:-1], 'right': edges[1:], 'count': counts}))
    interactive.update_layout(height=max(410, 310*len(columns)), showlegend=False)
    report.table(name+'_bins', pd.concat(tables, ignore_index=True))
    report.plot(name, fig, interactive, title, 'All finite observations included; zero-count bins may be invisible on the interactive log-count axis.' if log_y else '')


def dataset_plots(report, frame):
    counts = frame.groupby('speaker_id').agg(n_clips=('audio_id','size'), mean_wer=('wer','mean')).reset_index()
    report.table('dataset_summary', pd.DataFrame([{**wer_summary(frame.wer), 'speakers': len(counts),
        'median_clips_per_speaker': counts.n_clips.median(), 'max_clips_per_speaker': counts.n_clips.max(),
        'total_audio_hours': pd.to_numeric(frame.audio_seconds).sum()/3600 if 'audio_seconds' in frame else np.nan}]), True)
    report.table('dataset_speakers', counts)
    # log1p is invertible and includes zero, unlike log(WER).
    histogram(report, 'wer_distribution', {'WER (log1p scale)': np.log1p(frame.wer)}, 'Distribution of observed WER', 'log(1 + WER)', True)
    report.note('WER is a ratio: 1 = 100%; insertion-heavy clips can exceed 1. The WER histogram uses log(1 + WER), not clipping. Raw quantiles and counts are in dataset_summary.csv.')
    # Explicit raw-WER categories supplement the transformed histogram.
    counts_wer = pd.cut(frame.wer, WER_EDGES, labels=WER_LABELS, include_lowest=True).value_counts(sort=False)
    report.table('wer_ranges', counts_wer.rename_axis('wer_range').reset_index(name='clips'), True)
    histogram(report, 'speaker_characteristics', {'Clips per speaker': counts.n_clips, 'Mean WER per speaker': counts.mean_wer}, 'Speaker characteristics', '', True)
    report.table('extreme_wer_cases', frame.sort_values(['wer','audio_id'], ascending=[False,True]).head(20)[[c for c in IDS+['wer','reference_text','predicted_text'] if c in frame]], True)
    if 'audio_seconds' in frame:
        histogram(report, 'audio_duration', {'Audio duration': pd.to_numeric(frame.audio_seconds)}, 'Audio duration distribution', 'Seconds')


def exploratory_features(directory, data, assignments, report):
    """Use existing fold states only. Bigrams absent from a fold remain NaN."""
    states = [directory/'feature_states'/f'fold_{f}_state.json' for f in sorted(assignments.fold.unique())]
    if not all(p.exists() for p in states):
        report.note('Optional fold feature states missing: exploratory analysis uses fixed features only. No learned statistics were refitted.')
        return data.fixed.copy()
    parts = []
    for f, path in zip(sorted(assignments.fold.unique()), states):
        idx = np.flatnonzero(assignments.fold.to_numpy()==f)
        state = read_json(path)
        if state['fit_rows'] != len(assignments)-len(idx):
            raise ValueError('Fold state training count mismatch')
        part = transform_features(data, idx, state)
        part.index = idx
        parts.append(part)
    report.note('Learned features use saved fold-training states. Bigrams absent from a fold are missing, not zero; their correlations and distributions are conditional on availability. No feature fitting occurs.')
    return pd.concat(parts).sort_index()


def feature_plots(report, X, wer):
    summary = X.describe().T.rename(columns={'count':'available_clips'}).reset_index(names='feature')
    summary['missing_clips'] = len(X)-summary.available_clips
    report.table('feature_summary', summary)
    groups = {'Text': TEXT_FIXED+TEXT_LEARNED+COVERAGE, 'Phonetic structure/diversity': STRUCTURE+DIVERSITY,
              'Phoneme shares': UNIGRAMS, 'Bigram shares': [c for c in X if c.startswith('bi_')]}
    for group, cols in groups.items():
        cols = [c for c in cols if c in X]
        if not cols:
            continue
        # Box summaries use full data, no raw browser payload. Whiskers 5/95%; no omitted data in summary CSV.
        q = X[cols].quantile([0,.05,.25,.5,.75,.95,1])
        fig, ax = plt.subplots(figsize=(10, max(3.6,.27*len(cols)+1.6)))
        stats = [dict(label=c, med=q.loc[.5,c], q1=q.loc[.25,c], q3=q.loc[.75,c], whislo=q.loc[.05,c], whishi=q.loc[.95,c], fliers=[]) for c in cols]
        ax.bxp(stats, orientation='horizontal', showfliers=False, patch_artist=True, boxprops={'facecolor':'#A9CCD5'})
        ax.set_xlabel('Feature value (native units)'); ax.invert_yaxis()
        inter = go.Figure(go.Box(y=cols, q1=q.loc[.25], median=q.loc[.5], q3=q.loc[.75],
                                lowerfence=q.loc[.05], upperfence=q.loc[.95], orientation='h', name=group))
        inter.update_layout(height=max(410,24*len(cols)+160), yaxis=dict(autorange='reversed'), xaxis_title='Feature value (native units)')
        name = group.lower().replace(' ','_').replace('/','_')
        report.plot('features_'+name, fig, inter, group+' — feature distributions', 'Boxes show quartiles; whiskers are 5th/95th percentiles. Full min/max and availability are in feature_summary.csv. Different features have different units.')
    # Constant columns have undefined Pearson r; avoid spurious warnings.
    varying = X.nunique(dropna=True) > 1
    corr = X.loc[:, varying].corrwith(pd.Series(wer, index=X.index)).reindex(X.columns).rename('pearson_r').to_frame()
    corr['available_clips'] = X.notna().sum(); corr = corr.sort_values('pearson_r').reset_index(names='feature')
    report.table('feature_wer_correlations', corr)
    fig, ax = plt.subplots(figsize=(9,max(5,.19*len(corr))))
    ax.barh(corr.feature, corr.pearson_r, color=[COLORS[1] if v>0 else COLORS[0] for v in corr.pearson_r]); ax.axvline(0,color='black',lw=.7)
    ax.set_xlabel('Pearson r with WER'); ax.tick_params(axis='y',labelsize=7)
    inter = px.bar(corr,x='pearson_r',y='feature',orientation='h',hover_data=['available_clips']); inter.update_layout(height=max(500,19*len(corr)+100))
    report.plot('feature_wer_correlation',fig,inter,'Exploratory feature–WER correlations','Descriptive correlations only; no independent-clip p-values. Undefined correlations (constant features) are blank. Correlation does not establish incremental predictive value or causality.')
    # Restrict redundancy to features defined on every clip; fold-dependent bigrams excluded if absent.
    common = X.loc[:,X.notna().all()]
    matrix = common.corr(); matrix.to_csv(report.path/'feature_correlation_matrix.csv'); report.tables.append('feature_correlation_matrix')
    upper = matrix.where(np.triu(np.ones(matrix.shape,dtype=bool),k=1)).stack().rename('pearson_r').reset_index()
    upper.columns=['feature_a','feature_b','pearson_r']; upper['abs_r']=upper.pearson_r.abs()
    report.table('feature_redundancy',upper.sort_values('abs_r',ascending=False))
    fig,ax=plt.subplots(figsize=(13,12)); im=ax.imshow(matrix,vmin=-1,vmax=1,cmap='RdBu_r'); fig.colorbar(im,ax=ax,label='Pearson r',shrink=.7)
    ax.set_xticks(range(len(matrix)),matrix.columns,rotation=90,fontsize=6); ax.set_yticks(range(len(matrix)),matrix.index,fontsize=6)
    inter=go.Figure(go.Heatmap(z=matrix.to_numpy(),x=matrix.columns,y=matrix.index,zmin=-1,zmax=1,colorscale='RdBu',reversescale=True)); inter.update_layout(height=750)
    report.plot('feature_redundancy',fig,inter,'Feature redundancy — common feature set','Only features defined for every clip enter this matrix. Phoneme shares are compositional (sum to one); redundancy is expected.')


def performance_plots(report, summary, selected, development):
    order = [tuple(p) for p in selected['final_pairs']]
    if not development:
        summary = summary.set_index(KEY).loc[order].reset_index()
    report.table('model_metrics',summary,True)
    if development:
        # Same feature set for every family; constants retained for reference.
        view = summary[summary.feature_config.isin(['constant','all'])].copy()
        view = view.sort_values(['model','feature_config'])
    else:
        view = summary.set_index(KEY).loc[order].reset_index()
    view['pair'] = [label(p) for p in pairs(view)]
    fig, axes = plt.subplots(2,2,figsize=(11,7.5)); inter=make_subplots(rows=2,cols=2,subplot_titles=METRICS)
    for i, (ax, metric) in enumerate(zip(axes.flat,METRICS)):
        ax.barh(view.pair,view[metric],color=COLORS[0]); ax.invert_yaxis(); ax.set_xlabel(metric.upper()); ax.axvline(0,color='black',lw=.6)
        inter.add_trace(go.Bar(x=view[metric],y=view.pair,orientation='h',name=metric,hovertemplate='%{y}<br>'+metric+' %{x:.5f}<extra></extra>'),row=i//2+1,col=i%2+1)
        inter.update_yaxes(autorange='reversed',row=i//2+1,col=i%2+1)
    inter.update_layout(height=650,showlegend=False)
    report.plot('model_performance',fig,inter,'Model performance — matched full features and constants' if development else 'Frozen models — evaluation metrics',
                'MAE/RMSE/speaker-macro MAE: lower is better. R²: higher is better and may be negative or undefined. Evaluation order is frozen from development, never ranked by test scores.')
    if not development:
        return
    core = summary[summary.stage.eq('core') & summary.feature_config.ne('constant')]
    configs = list(dict.fromkeys(core.feature_config))
    # Stable scientific order from run_config rather than MAE order.
    from experiments import FEATURE_CONFIGS
    configs = [c for c in FEATURE_CONFIGS if c in configs]
    matrices = {m:core.pivot(index='model',columns='feature_config',values=m).reindex(columns=configs) for m in METRICS}
    mat=matrices['mae']; fig, ax=plt.subplots(figsize=(11,4.8)); im=ax.imshow(mat,cmap='viridis_r',aspect='auto'); fig.colorbar(im,ax=ax,label='Pooled OOF MAE')
    ax.set_xticks(range(len(mat.columns)),mat.columns,rotation=40,ha='right'); ax.set_yticks(range(len(mat)),mat.index)
    for i in range(len(mat)):
        for j in range(len(mat.columns)):
            v=mat.iloc[i,j]
            if pd.notna(v):
                ax.text(j,i,f'{v:.3f}',ha='center',va='center',fontsize=8,color='white' if v>(mat.min().min()+mat.max().max())/2 else 'black')
    inter=go.Figure()
    for m, matrix in matrices.items():
        inter.add_trace(go.Heatmap(z=matrix.to_numpy(),x=matrix.columns,y=matrix.index,visible=m=='mae',colorscale='Viridis',reversescale=m!='r2',colorbar={'title':m},hovertemplate='%{y}<br>%{x}<br>'+m+' %{z:.5f}<extra></extra>'))
    inter.update_layout(updatemenus=[{'buttons':[{'label':m,'method':'update','args':[{'visible':[x==m for x in METRICS]}]} for m in METRICS]}],height=500)
    report.plot('feature_configurations',fig,inter,'Core feature configurations — pooled out-of-fold results','All configurations use identical speaker-grouped folds; use the dropdown to select a metric. The heatmap does not include the four family-specific removals.')


def comparison_plot(report, name, frame, title):
    if frame.empty:
        report.note(f'No rows for {name}.'); return
    frame=frame.copy().reset_index(drop=True)
    frame['pair'] = [f'{r.control_model}: {r.control_config} → {r.extended_config}' if r.control_model == r.extended_model else f'{r.control_model}/{r.control_config} → {r.extended_model}/{r.extended_config}' for r in frame.itertuples()]
    report.table(name,frame,True)
    fig,ax=plt.subplots(figsize=(12,max(3.5,.36*len(frame)+1.5)))
    inter=go.Figure()
    for i,r in enumerate(frame.itertuples()):
        if np.isfinite(r.delta_ci_low) and np.isfinite(r.delta_ci_high):
            ax.plot([r.delta_ci_low,r.delta_ci_high],[i,i],color=COLORS[0],lw=1.5)
            inter.add_trace(go.Scatter(x=[r.delta_ci_low,r.delta_ci_high],y=[r.pair,r.pair],mode='lines',line={'color':COLORS[0]},showlegend=False,hovertemplate='CI endpoint %{x:.5f}<extra></extra>'))
        ax.scatter(r.delta_mae,i,color=COLORS[1],zorder=3)
    ax.set_yticks(range(len(frame)),frame.pair,fontsize=8); ax.invert_yaxis(); ax.axvline(0,color='#555555',ls='--'); ax.set_xlabel('Control MAE − extended MAE (positive = improvement; 95% cluster CI)')
    inter.add_trace(go.Scatter(x=frame.delta_mae,y=frame.pair,mode='markers',marker={'color':COLORS[1],'size':9},customdata=frame[['delta_ci_low','delta_ci_high','p_value','n_speakers','status']].to_numpy(),hovertemplate='%{y}<br>Δ MAE %{x:.5f}<br>95% CI [%{customdata[0]}, %{customdata[1]}]<br>p %{customdata[2]}<br>Speakers %{customdata[3]}<br>%{customdata[4]}<extra></extra>',showlegend=False))
    inter.add_vline(x=0,line_dash='dash'); inter.update_layout(yaxis={'autorange':'reversed'},xaxis_title='Control MAE − extended MAE',height=max(410,32*len(frame)+160))
    report.plot(name,fig,inter,title,'Positive ΔMAE favors the extended features. Intervals are saved 95% speaker-cluster bootstrap intervals. OOF intervals are descriptive, conditional on predictions; only the prespecified independent phonetic increment is confirmatory (production only). Missing intervals or p-values are not zero.')


def prediction_groups(path, wanted):
    """Stream long-form artifacts; retain only requested pairs (one row per clip)."""
    needed=KEY+IDS+['fold','actual_wer','predicted_wer','absolute_error']
    out={p:[] for p in wanted}
    for chunk in pd.read_csv(path,usecols=needed,dtype={c:str for c in IDS},chunksize=200000,float_precision='round_trip'):
        for pair, group in chunk.groupby(KEY,sort=False):
            if pair in out:
                out[pair].append(group)
    if any(not v for v in out.values()):
        raise ValueError('Missing requested prediction pair')
    return {p:pd.concat(v,ignore_index=True) for p,v in out.items()}


def align_predictions(pred, source, assignments=None):
    validate_ids(pred)
    if len(pred)!=len(source):
        raise ValueError('Incomplete predictions')
    cols=IDS+['wer','num_words','reference_text']+(['predicted_text'] if 'predicted_text' in source else [])
    df=pred.merge(source[cols],on=IDS,how='left',validate='one_to_one',indicator=True)
    if not df['_merge'].eq('both').all() or not np.allclose(df.actual_wer,df.wer,rtol=1e-10,atol=1e-12):
        raise ValueError('Prediction IDs or actual WER mismatch')
    if not np.isfinite(df[['actual_wer','predicted_wer','absolute_error']]).all().all() or (df[['actual_wer','predicted_wer','absolute_error']]<0).any().any() or not np.allclose(df.absolute_error,abs(df.actual_wer-df.predicted_wer),rtol=1e-10,atol=1e-12):
        raise ValueError('Invalid prediction values')
    if assignments is not None:
        folds=assignments.set_index('audio_id').fold
        if not np.array_equal(df.fold,df.audio_id.map(folds)):
            raise ValueError('Prediction fold mismatch')
    elif not df.fold.eq(-1).all():
        raise ValueError('Evaluation predictions have development fold labels')
    return df.drop(columns=['_merge','wer']).sort_values('audio_id').reset_index(drop=True)


def failure_cases(df):
    """Deterministic examples, not a random or representative population estimate."""
    residual=df.actual_wer-df.predicted_wer
    work=df.assign(residual=residual)
    selections=[]
    for name, sub, col, asc in [('largest_absolute_error',work,'absolute_error',False),
            ('underprediction',work[residual>0],'residual',False),('overprediction',work[residual<0],'residual',True),
            ('observed_wer_above_one',work[work.actual_wer>1],'actual_wer',False),
            ('zero_actual_wer',work[work.actual_wer==0],'absolute_error',False),
            ('typical_absolute_error',work.assign(distance=abs(work.absolute_error-work.absolute_error.median())),'distance',True)]:
        selections.append(sub.sort_values([col,'audio_id'],ascending=[asc,True]).head(5).assign(case_type=name))
    cols=['case_type']+KEY+IDS+['actual_wer','predicted_wer','absolute_error','residual','reference_text','predicted_text']
    return pd.concat(selections,ignore_index=True).reindex(columns=cols)


def diagnostic_plots(report, data, source, assignments, summary):
    all_bins=[]; all_cases=[]; checks=[]; density_tables=[]; residual_tables=[]
    n=len(data); fig,axes=plt.subplots(n,2,figsize=(11,4.2*n),squeeze=False)
    inter=make_subplots(rows=1,cols=2,subplot_titles=['Actual vs predicted','Residual distribution'])
    # Per model density grids use a shared transformed range across all models.
    vmax=max(max(df.actual_wer.max(),df.predicted_wer.max()) for df in data.values())
    limit=max(np.log1p(vmax),.01); edges=np.linspace(0,limit,51)
    rmax=max((df.actual_wer-df.predicted_wer).abs().max() for df in data.values()); rlimit=max(np.log1p(rmax),.01); redges=np.linspace(-rlimit,rlimit,61)
    for i,(pair,df) in enumerate(data.items()):
        df=align_predictions(df,source,assignments)
        expected=pair_rows(summary,pair).iloc[0]
        # Recompute these metrics as an integrity check, not model selection.
        from experiments import regression_metrics, speaker_macro_mae
        got=regression_metrics(df.actual_wer,df.predicted_wer)
        got['speaker_macro_mae']=speaker_macro_mae(df.actual_wer,df.predicted_wer,df.speaker_id)
        for m in METRICS:
            if not ((got[m] is None and pd.isna(expected[m])) or (got[m] is not None and np.isclose(got[m],expected[m],rtol=1e-8,atol=1e-10))):
                raise ValueError(f'Prediction metric mismatch: {pair} {m}')
        checks.append(dict(zip(KEY,pair),**got))
        a,p=np.log1p(df.actual_wer),np.log1p(df.predicted_wer)
        H,_,_=np.histogram2d(a,p,bins=[edges,edges])
        if int(H.sum()) != len(df):
            raise ValueError('Density bins lost observations')
        ax=axes[i,0]; im=ax.pcolormesh(edges,edges,np.log1p(H.T),cmap='Blues',shading='auto'); fig.colorbar(im,ax=ax,label='log(1 + count)'); ax.plot([0,limit],[0,limit],'--',color=COLORS[1],lw=1)
        ax.set(xlabel='log(1 + actual WER)',ylabel='log(1 + predicted WER)',title=label(pair)); ax.set_aspect('equal',adjustable='box')
        centers=(edges[:-1]+edges[1:])/2
        inter.add_trace(go.Heatmap(x=centers,y=centers,z=np.log1p(H.T),customdata=H.T,colorscale='Blues',colorbar={'title':'log(1+count)','x':.43},visible=i==0,hovertemplate='Actual log1p %{x:.3f}<br>Predicted log1p %{y:.3f}<br>Clips %{customdata}<extra></extra>'),row=1,col=1)
        xbin,ybin=np.indices(H.shape); density_tables.append(pd.DataFrame({'model':pair[0],'feature_config':pair[1],'actual_left':edges[xbin.ravel()],'actual_right':edges[xbin.ravel()+1],'predicted_left':edges[ybin.ravel()],'predicted_right':edges[ybin.ravel()+1],'count':H.ravel().astype(int)}))
        r=df.actual_wer-df.predicted_wer; rt=np.sign(r)*np.log1p(abs(r)); counts,_=np.histogram(rt,bins=redges)
        if counts.sum() != len(df):
            raise ValueError('Residual bins lost observations')
        ax=axes[i,1]; ax.bar(redges[:-1],counts,width=np.diff(redges),align='edge',color=COLORS[0]); ax.axvline(0,color=COLORS[1],ls='--'); ax.set(xlabel='Signed log(1 + |residual|)',ylabel='Clips',title=label(pair))
        inter.add_trace(go.Bar(x=(redges[:-1]+redges[1:])/2,y=counts,width=np.diff(redges),visible=i==0,showlegend=False,hovertemplate='Residual bin center %{x:.3f}<br>Clips %{y}<extra></extra>'),row=1,col=2)
        residual_tables.append(pd.DataFrame({'model':pair[0],'feature_config':pair[1],'left':redges[:-1],'right':redges[1:],'count':counts}))
        for column, boundaries, names in [('num_words',LENGTH_EDGES,LENGTH_LABELS),('actual_wer',WER_EDGES,WER_LABELS)]:
            all_bins.append(bin_summary(df,column,boundaries,names).assign(model=pair[0],feature_config=pair[1],grouping=column))
        all_cases.append(failure_cases(df))
    inter.update_xaxes(title_text='log(1 + actual WER)',row=1,col=1); inter.update_yaxes(title_text='log(1 + predicted WER)',row=1,col=1)
    inter.update_xaxes(title_text='Signed log(1 + |residual|)',row=1,col=2); inter.update_yaxes(title_text='Clips',row=1,col=2)
    inter.add_shape(type='line',x0=0,y0=0,x1=limit,y1=limit,line={'dash':'dash','color':COLORS[1]},row=1,col=1)
    inter.update_layout(height=500,updatemenus=[{'buttons':[{'label':label(p),'method':'update','args':[{'visible':[j//2==i for j in range(2*n)]}]} for i,p in enumerate(data)]}])
    report.table('prediction_metric_check',pd.DataFrame(checks)); report.table('prediction_density_bins',pd.concat(density_tables)); report.table('residual_histogram_bins',pd.concat(residual_tables))
    report.plot('prediction_diagnostics',fig,inter,'Actual vs predicted WER and residuals','Density and residual histograms aggregate every clip; no sampling or clipping. Axes use invertible log1p transforms. Residual = actual − predicted; positive indicates underprediction. Select a model in the dropdown.')
    bins=pd.concat(all_bins,ignore_index=True); report.table('stratified_errors',bins)
    for column,title in [('num_words','Sentence length (reference words)'),('actual_wer','Observed WER range')]:
        b=bins[bins.grouping.eq(column)].copy(); b['pair']=[label(p) for p in pairs(b)]
        fig,axes=plt.subplots(2,1,figsize=(9,7)); inter=make_subplots(rows=2,cols=1,subplot_titles=['MAE','Mean signed residual'])
        for i,(p,g) in enumerate(b.groupby('pair',sort=False)):
            for j,m in enumerate(['mae','mean_residual']):
                axes[j].plot(g.bin.astype(str),g[m],marker='o',label=p,color=COLORS[i%len(COLORS)]); axes[j].set_ylabel(m); axes[j].axhline(0,color='#555555',lw=.5)
                inter.add_trace(go.Scatter(x=g.bin.astype(str),y=g[m],mode='lines+markers',name=p,legendgroup=p,showlegend=j==0,customdata=g[['n_clips','n_speakers','rmse']].to_numpy(),hovertemplate='%{x}<br>Value %{y:.4f}<br>Clips %{customdata[0]}<br>Speakers %{customdata[1]}<br>RMSE %{customdata[2]:.4f}<extra></extra>'),row=j+1,col=1)
        axes[0].legend(fontsize=8); axes[1].set_xlabel(title); inter.update_layout(height=650)
        report.plot('errors_by_'+column,fig,inter,'Prediction errors by '+title,'All clips included. Empty bins are undefined; hover or consult CSV for clip/speaker support. WER-based strata are outcome-conditioned diagnostics, not predictors.')
    report.table('failure_cases',pd.concat(all_cases,ignore_index=True),True)
    if 'predicted_text' not in source:
        report.note('Optional predicted_text column missing; transcription examples contain reference text only.')
    report.note('Failure examples are deterministic: five highest absolute errors, largest positive/negative residuals, highest observed WER above 1, highest errors at zero actual WER, and closest to median absolute error per pair. Cases can repeat; they illustrate behavior, not prevalence.')


def speaker_plot(report, table, selected, summary, source):
    required=set(KEY+['speaker_id','n_clips','mae','rmse'])
    if not required.issubset(table) or table.duplicated(KEY+['speaker_id']).any():
        raise ValueError('Invalid speaker metrics')
    if set(pairs(table.drop_duplicates(KEY)))!=set(pairs(summary)):
        raise ValueError('Speaker metric pair mismatch')
    expected=source.groupby('speaker_id').size().sort_index()
    for pair,g in table.groupby(KEY):
        counts=g.set_index('speaker_id').n_clips.sort_index()
        if not counts.index.equals(expected.index) or not np.array_equal(counts,expected):
            raise ValueError('Speaker metric counts mismatch')
        s=pair_rows(summary,pair).iloc[0]
        if not np.isclose(g.mae.mean(),s.speaker_macro_mae) or not np.isclose(np.average(g.mae,weights=g.n_clips),s.mae):
            raise ValueError('Speaker MAE mismatch')
    report.table('speaker_metrics',table)
    family=selected['primary_family']; primary=table[(table.model==family)&table.feature_config.isin(['text_coverage','all'])]
    control=primary[primary.feature_config=='text_coverage']; full=primary[primary.feature_config=='all']
    paired=control.merge(full,on='speaker_id',suffixes=('_control','_full'),validate='one_to_one')
    paired['delta_mae']=paired.mae_control-paired.mae_full; report.table('speaker_phonetic_increment',paired)
    fig,axes=plt.subplots(1,2,figsize=(11,4.6)); axes[0].scatter(paired.mae_control,paired.mae_full,s=16,alpha=.65,color=COLORS[0]); top=max(paired.mae_control.max(),paired.mae_full.max(),.001); axes[0].plot([0,top],[0,top],'--',color=COLORS[1]); axes[0].set(xlabel='Control speaker MAE',ylabel='Full speaker MAE')
    axes[1].scatter(paired.n_clips_control,paired.delta_mae,s=16,alpha=.65,color=COLORS[0]); axes[1].axhline(0,color=COLORS[1],ls='--'); axes[1].set(xlabel='Clips per speaker',ylabel='Control − full speaker MAE')
    inter=make_subplots(rows=1,cols=2,subplot_titles=['Speaker error comparison','Increment vs speaker support'])
    for j,(x,y) in enumerate([('mae_control','mae_full'),('n_clips_control','delta_mae')]):
        inter.add_trace(go.Scattergl(x=paired[x],y=paired[y],mode='markers',text=paired.speaker_id,customdata=paired.n_clips_control,hovertemplate='Speaker %{text}<br>x %{x:.4g}<br>y %{y:.4g}<br>Clips %{customdata}<extra></extra>',showlegend=False),row=1,col=j+1)
        inter.update_xaxes(title_text=x,row=1,col=j+1); inter.update_yaxes(title_text=y,row=1,col=j+1)
    inter.add_shape(type='line',x0=0,y0=0,x1=top,y1=top,line={'dash':'dash'},row=1,col=1); inter.add_hline(y=0,row=1,col=2,line_dash='dash')
    report.plot('speaker_increment',fig,inter,'Speaker-level phonetic increment','One point per speaker, all included. Positive delta favors full features. Clip counts are shown because individual speaker estimates vary in precision.')
    # One trace per model/config; only one visible by default, no clip-level browser payload.
    inter=go.Figure(); unique=list(table.groupby(KEY,sort=True)); default=(family,'all')
    for pair,g in unique:
        inter.add_trace(go.Scattergl(x=g.n_clips,y=g.mae,text=g.speaker_id,customdata=g.rmse,mode='markers',name=label(pair),visible=pair==default,hovertemplate='Speaker %{text}<br>Clips %{x}<br>MAE %{y:.5f}<br>RMSE %{customdata:.5f}<extra></extra>'))
    inter.update_layout(xaxis_title='Clips per speaker',yaxis_title='Speaker MAE',updatemenus=[{'buttons':[{'label':label(p),'method':'update','args':[{'visible':[q==p for q,_ in unique]}]} for p,_ in unique]}])
    fig,ax=plt.subplots(figsize=(7,4)); g=pair_rows(table,default); ax.scatter(g.n_clips,g.mae,s=15,alpha=.65,color=COLORS[0]); ax.set(xlabel='Clips per speaker',ylabel='Speaker MAE',title=label(default))
    report.plot('speaker_errors',fig,inter,'Speaker-level error exploration','Static figure shows the development-selected family with full features. Interactive dropdown includes every available configuration.')


def analysis_stage(report, directory, prefix, source, summary, selected, assignments=None):
    development=prefix=='cv'
    data=prepare_dataset(source)
    source=source.sort_values('audio_id').reset_index(drop=True).copy()
    source['num_words']=data.fixed.num_words
    dataset_plots(report,source)
    if development:
        X=exploratory_features(directory,data,assignments,report)
        feature_plots(report,X,data.metadata.wer)
    performance_plots(report,summary,selected,development)
    comparisons=read_csv(directory/f'{prefix}_comparisons.csv',['comparison','control_model','control_config','extended_model','extended_config','delta_mae','delta_ci_low','delta_ci_high','p_value','status','n_speakers'])
    if not development and set(comparisons.status) - ({'smoke_only'} if report.smoke else {'primary_independent','exploratory_independent'}):
        raise ValueError('Unexpected evaluation comparison status')
    if development and set(comparisons.status) - ({'smoke_only'} if report.smoke else {'exploratory_oof'}):
        raise ValueError('Unexpected development comparison status')
    report.table('all_comparisons',comparisons)
    comparison_plot(report,'phonetic_increment',comparisons[comparisons.comparison.eq('phonetic_increment')],'Incremental predictive value of phonetics')
    if development:
        ablation=directory/'ablation_summary.csv'
        expected=comparisons[comparisons.comparison.isin(['add_group','remove_group'])].reset_index(drop=True)
        if ablation.exists():
            saved=read_csv(ablation)
            pd.testing.assert_frame_equal(saved,expected,check_dtype=False)
        else:
            report.note('Optional ablation_summary.csv missing; reconstructed from cv_comparisons.csv.')
        for kind,title in [('add_group','Add one phonetic group to control'),('remove_group','Restore one omitted phonetic group to full features')]:
            comparison_plot(report,kind,expected[expected.comparison.eq(kind)],title)
        fold_path=directory/'cv_fold_metrics.csv'
        if fold_path.exists():
            folds=read_csv(fold_path,KEY+['fold','mae']); report.table('fold_metrics',folds)
            fig,ax=plt.subplots(figsize=(9,4.8)); g=folds[folds.feature_config.isin(['all','constant'])].copy(); g['pair']=[label(p) for p in pairs(g)]
            for i,(p,sub) in enumerate(g.groupby('pair')): ax.plot(sub.fold,sub.mae,marker='o',label=p,color=COLORS[i%len(COLORS)])
            ax.set(xlabel='Validation fold',ylabel='Fold MAE'); ax.legend(fontsize=8,ncol=2)
            inter=px.line(g.sort_values('fold'),x='fold',y='mae',color='pair',markers=True,hover_data=['n_val','val_speakers'])
            report.plot('fold_performance',fig,inter,'Fold-level performance variability','Fold scores are descriptive; folds share training observations. They are not independent replicates.')
        else: report.note('Optional fold metrics missing; fold plot skipped.')
    else:
        comparison_plot(report,'secondary_comparisons',comparisons[~comparisons.comparison.eq('phonetic_increment')],'Secondary independent comparisons')
    family=selected['primary_family']; wanted=list(dict.fromkeys([(family,'text_coverage'),(family,'all'),tuple(selected['best_predictive_model'])]))
    prediction_path=directory/f'{prefix}_predictions.csv.gz'
    if prediction_path.exists():
        diagnostic_plots(report,prediction_groups(prediction_path,wanted),source,assignments,summary)
    else: report.note(f'Optional {prediction_path.name} missing; prediction density, residuals, strata and failure examples skipped.')
    speaker_path=directory/f'{prefix}_speaker_metrics.csv'
    if speaker_path.exists(): speaker_plot(report,read_csv(speaker_path),selected,summary,source)
    else: report.note(f'Optional {speaker_path.name} missing; speaker model diagnostics skipped.')
    report.note('No estimator-specific feature importance is calculated. Saved paired group additions/removals quantify predictive contribution more fairly across models and correlated features; permutation importance would require a separate development-only protocol.')
    report.html()


def generate(run_dir, train, output, include_evaluation=False, test=None):
    run_dir,train,output=map(Path,(run_dir,train,output))
    if output.exists(): raise FileExistsError(f'Use a new output directory: {output}')
    if test is not None and not include_evaluation: raise ValueError('--test requires --include-evaluation')
    run,selected,summary=check_run(run_dir); smoke=run['smoke']
    assignments=read_csv(run_dir/'fold_assignments.csv',IDS+['fold']).sort_values('audio_id').reset_index(drop=True)
    validate_ids(assignments)
    if set(assignments.fold)!=set(range(run['folds'])) or assignments.groupby('speaker_id').fold.nunique().max()!=1:
        raise ValueError('Invalid speaker-grouped folds')
    source=source_rows(train,assignments,run['training_data'],smoke)
    report=Report(output/'development','Development — speaker-grouped out-of-fold analysis',smoke)
    report.note(f"Frozen development-selected family: {selected['primary_family']}; best predictive pair: {label(selected['best_predictive_model'])}. Selection is never updated by visualization.")
    analysis_stage(report,run_dir,'cv',source,summary,selected,assignments)
    links=['<li><a href="development/dashboard.html">Development and exploratory dashboard</a></li>']
    if include_evaluation:
        record,test_summary=check_evaluation(run_dir,run,selected)
        if smoke:
            test=Path(test) if test is not None else train
            test_ids=read_csv(run_dir/'smoke_holdout_ids.csv',IDS)
        else:
            if test is None: raise ValueError('Production evaluation requires --test')
            test=Path(test)
            # Source hash and manifest are checked before evaluation data are read.
            if sha256(test)!=record['sha256']: raise ValueError('Evaluation dataset hash mismatch')
            if (run_dir/'test_predictions.csv.gz').exists():
                first=tuple(selected['final_pairs'][0]); test_ids=prediction_groups(run_dir/'test_predictions.csv.gz',[first])[first][IDS]
            else:
                test_ids=pd.read_csv(test,usecols=IDS,dtype=str,keep_default_na=False)
        require_disjoint(assignments,test_ids)
        evaluation=source_rows(test,test_ids,record,smoke)
        title='Reserved preliminary holdout — frozen evaluation' if smoke else 'Independent test-other — frozen evaluation'
        report=Report(output/'evaluation',title,smoke)
        report.note('Evaluation is read-only and separate from development. Do not use these results for feature or model selection.')
        analysis_stage(report,run_dir,'test',evaluation,test_summary,selected)
        links.append('<li><a href="evaluation/dashboard.html">Frozen evaluation dashboard</a></li>')
    stamp='PRELIMINARY SMOKE — NOT FINAL RESULTS' if smoke else 'Development and frozen evaluation are distinct stages'
    (output/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>CS506 Results</title><h1>CS506 WER results</h1><p>'+stamp+'</p><ul>'+''.join(links)+'</ul>',encoding='utf-8')
    (output/'run_manifest.json').write_text(json.dumps({'smoke':smoke,'evaluation_included':include_evaluation,'run_config_sha256':sha256(run_dir/'run_config.json'),'selection_sha256':sha256(run_dir/'selected_models.json'),'train_sha256':run['training_data']['sha256'],'evaluation_sha256':record['sha256'] if include_evaluation else None,'visualize_sha256':sha256(__file__)},indent=2),encoding='utf-8')
    print(f'Visualization complete: {output}/index.html')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--train',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--include-evaluation',action='store_true')
    parser.add_argument('--test',type=Path,help='Processed evaluation source; required for production evaluation')
    args=parser.parse_args(argv)
    generate(args.run_dir,args.train,args.output_dir,args.include_evaluation,args.test)


if __name__=='__main__':
    main()
