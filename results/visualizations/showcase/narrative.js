/* Phonetic Lab 2.1: read-only presentation of committed research outputs. */
'use strict';
const $ = id => document.getElementById(id);
const C = {teal:'#5eead4',blue:'#60bdf8',violet:'#b9a2ff',red:'#ff9aab',muted:'#a6b6ca',grid:'#28364a',neutral:'#8394aa'};
const N = Number;
const pct = (v,d=1) => (100*N(v)).toFixed(d)+'%';
const pp = (v,d=2) => (100*N(v)).toFixed(d);
const integer = v => N(v).toLocaleString('en-US');
const D = {};
const files = {
  evaluation:'../study_v1/evaluation/phonetic_increment.csv',
  development:'../study_v1/development/phonetic_increment.csv',
  devData:'../study_v1/development/dataset_summary.csv',
  testData:'../study_v1/evaluation/dataset_summary.csv',
  frequency:'../../words/error_by_frequency.csv',
  density:'../../words/error_by_density_within_frequency.csv',
  odds:'../../words/logit_odds_ratios.csv',
  same:'../../words/top30_same_sound_substitutions.csv',
  distance:'../../words/substitution_pronunciation_distance.csv',
  similarity:'../../words/consonant_similarity_vs_chance.csv',
  summary:'../../summary_clip_prediction.csv',
  practical:'../../estimation/test_practical.csv',
  wer:'../../cross_model/error_summary.csv',
  agreement:'../../cross_model/agreement.csv',
  reduction:'../../cross_model/paired_reduction.csv',
  deltas:'../../words/model_deltas.csv',
  testMetrics:'../../estimation/test_metrics.csv',
  cvMetrics:'../../estimation/cv_summary.csv',
  testComparisons:'../../estimation/test_comparisons.csv',
  devRanges:'../study_v1/development/wer_ranges.csv',testRanges:'../study_v1/evaluation/wer_ranges.csv',
  devDuration:'../study_v1/development/audio_duration_bins.csv',testDuration:'../study_v1/evaluation/audio_duration_bins.csv',
  devMetrics:'../study_v1/development/model_metrics.csv',
  topWords:'../../words/top30_error_words.csv',topPairs:'../../words/top30_substitution_pairs.csv',
  consonantMatrix:'../../words/consonant_confusion_matrix.csv',transfer:'../../estimation/transfer.csv',
  difficultyTransfer:'../../cross_model/difficulty_transfer.csv'
};
// CSV parser handles quoted commas, line breaks, doubled quotes and CRLF.
function csv(text) {
  text=text.replace(/^\uFEFF/,'');
  const rows=[]; let row=[], field='', quoted=false;
  for(let i=0;i<text.length;i++) {
    const c=text[i];
    if(quoted) {
      if(c==='"' && text[i+1]==='"'){field+='"';i++;}
      else if(c==='"') quoted=false;
      else field+=c;
    } else if(c==='"' && field==='') quoted=true;
    else if(c===','){row.push(field);field='';}
    else if(c==='\n'||c==='\r') {
      if(c==='\r'&&text[i+1]==='\n')i++;
      row.push(field);rows.push(row);row=[];field='';
    } else field+=c;
  }
  if(quoted) throw Error('Unterminated CSV quote');
  if(row.length||field){row.push(field);rows.push(row);}
  const header=rows.shift();
  if(!header)throw Error('Empty CSV');
  return rows.filter(r=>r.some(x=>x!=='')).map((r,i)=>{
    if(r.length!==header.length)throw Error('CSV row '+(i+2)+' has unexpected length');
    return Object.fromEntries(header.map((h,j)=>[h,r[j]]));
  });
}
async function read(path) {
  const r=await fetch(path,{cache:'no-cache'});
  if(!r.ok)throw Error(path+': HTTP '+r.status);
  return csv(await r.text());
}
function node(tag,text,cls) {
  const n=document.createElement(tag);
  if(text!==undefined)n.textContent=text;
  if(cls)n.className=cls;
  return n;
}
function set(id,text){$(id).textContent=text;}
function stats(id,items) {
  $(id).replaceChildren(...items.map(([label,value])=>{
    const e=node('div',undefined,'stat');
    e.append(node('span',label),node('strong',value));return e;
  }));
}
function fail(e){
  console.error(e);
  const s=$('release-status');
  if(s){s.textContent='Some saved results could not be displayed: '+e.message;s.classList.add('error');}
}
// Keep keyboard focus on the same control while switching related views.
function tabs(id,render,initial) {
  const root=$(id),buttons=[...root.querySelectorAll('button[data-view]')];
  let selected=initial||buttons.find(b=>b.getAttribute('aria-pressed')==='true')?.dataset.view||buttons[0].dataset.view;
  async function select(v){
    selected=v;
    buttons.forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.view===v)));
    try{await render(v);}catch(e){fail(e);}
  }
  buttons.forEach(b=>b.addEventListener('click',()=>select(b.dataset.view)));
  return {select,start:()=>select(selected)};
}
const axis={gridcolor:C.grid,zerolinecolor:C.muted,automargin:true,tickfont:{size:11}};
async function plot(id,traces,layout={}) {
  const n=$(id);
  const {xaxis={},yaxis={},...other}=layout;
  await Plotly.react(n,traces,{
    paper_bgcolor:'transparent',plot_bgcolor:'transparent',
    font:{family:'system-ui,sans-serif',color:C.muted,size:12},
    margin:{l:42,r:30,t:16,b:50},showlegend:false,
    hoverlabel:{bgcolor:'#182538',font:{color:'#eff5ff'}},
    ...other,xaxis:{...axis,...xaxis},yaxis:{...axis,...yaxis}
  },{responsive:true,displayModeBar:false,displaylogo:false});
}
function errorBars(values,low,high) {
  return {type:'data',symmetric:false,array:values.map((v,i)=>Math.max(0,high[i]-v)),
    arrayminus:values.map((v,i)=>Math.max(0,v-low[i])),color:C.muted,thickness:1.2,width:4};
}
function bars(labels,values,colors,lo,hi,digits=1,suffix='') {
  return {type:'bar',orientation:'h',y:labels,x:values,marker:{color:colors},
    text:values.map(v=>v.toFixed(digits)+suffix),textposition:'auto',
    insidetextfont:{color:'#07141e',size:12},outsidetextfont:{color:'#eff5ff',size:11},
    error_x:lo&&hi?errorBars(values,lo,hi):undefined,
    hovertemplate:'%{y}<br>%{x:.'+digits+'f}'+suffix+'<extra></extra>'};
}
function horizontal(max,title) {
  return {margin:{l:8,r:25,t:10,b:50},yaxis:{autorange:'reversed',automargin:true,showgrid:false},
    xaxis:{range:[0,max],title:{text:title},rangemode:'tozero'}};
}
function wave(){
  const w=$('wave');if(!w)return;
  const ns='http://www.w3.org/2000/svg',svg=document.createElementNS(ns,'svg');
  svg.setAttribute('viewBox','0 0 900 120');svg.setAttribute('preserveAspectRatio','none');
  for(let i=0;i<150;i++){
    const l=document.createElementNS(ns,'line'),amp=6+48*Math.abs(Math.sin(i*1.81)*Math.cos(i*.095));
    for(const [k,v] of Object.entries({x1:i*6,x2:i*6,y1:60-amp,y2:60+amp,stroke:i<50?C.blue:i<100?C.teal:C.violet,'stroke-width':2.6,'stroke-linecap':'round'}))l.setAttribute(k,v);
    svg.append(l);
  }w.replaceChildren(svg);
}
function transcript(label,text,output=false){
  const b=node('div',undefined,'transcript-block'+(output?' transcript-output':''));
  b.append(node('div',label,'eyebrow'),node('p',text.trim()));return b;
}
function clipOutput(c,m){
  const r=c.models[m],b=node('div');
  b.append(transcript(m+' · Whisper output',r.predicted_text,true),
    node('div',pct(r.wer)+' WER · '+r.substitutions+' substitutions · '+r.deletions+' deletions · '+r.insertions+' insertions','micro'));
  return b;
}
async function cases(){
  const first=D.cases[0];
  $('opening-case').replaceChildren(transcript('Correct transcript',first.reference),clipOutput(first,'base.en'),
    node('p','Independent test clip '+first.id+' · selected illustration','micro'));
  const sel=$('case-choice');
  D.cases.forEach(c=>{const o=node('option',c.label);o.value=c.id;sel.append(o);});
  let model='base.en';
  function render(){const c=D.cases.find(x=>x.id===sel.value)||first;
    $('case-ref').replaceChildren(transcript('Correct transcript · '+c.id,c.reference));
    $('case-output').replaceChildren(clipOutput(c,model));}
  sel.addEventListener('change',render);
  await tabs('case-models',m=>{model=m;render();}).start();
}
async function hypothesis(){
  const primary=stage=>D[stage].find(x=>x.control_model==='hist_gradient_boosting'&&x.extended_config==='all');
  // A shared x-axis makes the scale of the two stages comparable.
  const max=Math.max(...['development','evaluation'].flatMap(s=>[Math.abs(N(primary(s).delta_ci_low)*100),Math.abs(N(primary(s).delta_ci_high)*100)]))*1.25;
  await tabs('hypothesis-views',async stage=>{
    const r=primary(stage);
    stats('hypothesis-metrics',[['Text + coverage MAE',pp(r.control_mae)+' pp'],['With phonetics MAE',pp(r.extended_mae)+' pp'],['Improvement',pp(r.delta_mae,3)+' pp']]);
    const v=N(r.delta_mae)*100,lo=N(r.delta_ci_low)*100,hi=N(r.delta_ci_high)*100;
    await plot('hypothesis-plot',[{type:'scatter',mode:'markers',x:[v],y:[0],marker:{size:12,color:C.teal},error_x:errorBars([v],[lo],[hi]),
      customdata:[[lo,hi]],hovertemplate:'Improvement %{x:.4f} pp<br>95% CI %{customdata[0]:.4f} to %{customdata[1]:.4f}<extra></extra>'}],
      {xaxis:{range:[-max,max],title:{text:'Change in MAE (pp) · positive is better'},zeroline:true,zerolinewidth:2},yaxis:{range:[-1,1],showticklabels:false,showgrid:false,zeroline:false},margin:{l:16,r:16,t:12,b:50}});
    set('hypothesis-note',(stage==='evaluation'?'Frozen independent comparison, 33 speakers; paired sign-flip p = '+N(r.p_value).toFixed(3):'Speaker-grouped out-of-fold development, 1,166 speakers')+'. The 95% speaker-bootstrap interval spans zero ('+pp(r.delta_ci_low,3)+' to '+pp(r.delta_ci_high,3)+' pp). No detectable incremental gain; this is not proof of equivalence.');
  }).start();
}
function groupFrequency(rows,match){
  const a=rows.filter(r=>r.band!=='OOV'&&match(r)),n=a.reduce((s,r)=>s+N(r.n),0),errors=a.reduce((s,r)=>s+N(r.errors),0);
  return {n,rate:errors/n};
}
async function word(){
  const rare=groupFrequency(D.frequency,r=>N(r.lo)<3),common=groupFrequency(D.frequency,r=>N(r.lo)>=6),oov=D.frequency.find(r=>r.band==='OOV');
  await tabs('word-views',async view=>{
    if(view==='frequency'){
      set('word-key',pct(rare.rate)+' of rare words vs '+pct(common.rate)+' of common words · '+(rare.rate/common.rate).toFixed(1)+'× as often.');
      const f=D.frequency.filter(r=>r.band!=='OOV'),v=f.map(r=>100*N(r.rate));
      await plot('word-plot',[{type:'scatter',mode:'lines+markers',x:f.map(r=>N(r.lo)+.25),y:v,customdata:f.map(r=>[r.band,integer(r.n),pct(r.ci_low),pct(r.ci_high)]),marker:{color:C.teal,size:7},line:{color:C.teal,width:2.5},error_y:errorBars(v,f.map(r=>100*N(r.ci_low)),f.map(r=>100*N(r.ci_high))),hovertemplate:'Zipf %{customdata[0]}<br>%{y:.1f}% error<br>%{customdata[1]} tokens<br>95% CI %{customdata[2]}–%{customdata[3]}<extra></extra>'}],
      {xaxis:{title:{text:'Word frequency (Zipf scale)'},tickvals:[1,2,3,4,5,6,7,8]},yaxis:{title:{text:'Substituted or deleted (%)'},rangemode:'tozero'}});
      set('word-note','Development base.en · 4.82 million alphabetic reference tokens. Words absent from the frequency list are separate: '+pct(oov.rate)+' error ('+integer(oov.n)+' tokens). Hover for support and uncertainty.');
    }else if(view==='neighbours'){
      set('word-key','Within frequency groups, high-neighbour words often have higher raw error rates.');
      const groups=['<3','3-4','4-5','5-6','>=6'],bands=['0','1-2','3-5','6-10','11-20','21+'];
      const lookup=(g,b)=>D.density.find(r=>r.freq_band===g&&r.density_band===b);
      const z=groups.map(g=>bands.map(b=>{const r=lookup(g,b);return r&&r.rate!==''?100*N(r.rate):null;}));
      const custom=groups.map(g=>bands.map(b=>{const r=lookup(g,b);return r?[integer(r.n),r.ci_low===''?'—':pct(r.ci_low),r.ci_high===''?'—':pct(r.ci_high)]:['0','—','—'];}));
      // Text labels preserve within-row comparisons even when absolute rates differ greatly.
      await plot('word-plot',[{type:'heatmap',x:bands,y:groups,z,customdata:custom,
        text:z.map(row=>row.map(v=>v===null?'—':v.toFixed(1)+'%')),texttemplate:'%{text}',textfont:{size:10,color:'#eff5ff'},
        colorscale:[[0,'#152034'],[.25,'#255166'],[1,'#267b78']],zmin:0,zmax:Math.max(...z.flat().filter(x=>x!==null)),
        colorbar:{title:{text:'Error %'},thickness:10},hoverongaps:false,hovertemplate:'Zipf %{y}<br>%{x} neighbours<br>%{z:.1f}% error<br>%{customdata[0]} tokens<br>95% CI %{customdata[1]}–%{customdata[2]}<extra></extra>'}],
      {xaxis:{title:{text:'One-sound-away dictionary neighbours'},type:'category'},yaxis:{title:{text:'Zipf frequency'},autorange:'reversed',type:'category'},margin:{l:35,r:35,t:15,b:58}});
      set('word-note','Descriptive rates within broad frequency bands. Empty cells have no observations. Word length and frequency still vary within bands; use the adjusted view for conditional associations.');
    }else{
      set('word-key','More common sound-alikes and pronunciation variants remain associated with errors after adjustment.');
      const terms=[['log_density','Neighbour count'],['log_more_frequent_neighbours','More common neighbours'],['n_variants','Pronunciation variants'],['one_homophone_combined','One homophone vs none']];
      const r=terms.map(([k,l])=>({...D.odds.find(x=>x.term===k),label:l}));
      const v=r.map(x=>N(x.odds_ratio)),lo=r.map(x=>N(x.ci_low)),hi=r.map(x=>N(x.ci_high));
      await plot('word-plot',[{type:'scatter',mode:'markers',x:v,y:r.map(x=>x.label),marker:{size:10,color:v.map((_,i)=>lo[i]>1||hi[i]<1?C.teal:C.neutral)},error_x:errorBars(v,lo,hi),customdata:r.map((x,i)=>[lo[i],hi[i]]),hovertemplate:'%{y}<br>OR %{x:.3f}<br>95% CI %{customdata[0]:.3f}–%{customdata[1]:.3f}<extra></extra>'}],
      {xaxis:{type:'log',title:{text:'Adjusted odds ratio (log scale)'},tickvals:[.8,1,1.2,1.5]},yaxis:{autorange:'reversed',showgrid:false},shapes:[{type:'line',x0:1,x1:1,yref:'paper',y0:0,y1:1,line:{color:C.muted,dash:'dot'}}]});
      set('word-note','Logistic regression with lexical controls; two-way speaker and word-type clustered 95% intervals. Neighbour and variant measures are per standard deviation; homophone contrast is one vs none. Associations are not causal.');
    }
  }).start();
}
async function sounds(){
  let selected=0;
  await tabs('sound-views',async view=>{
    const root=$('sound-content');
    const previous=$('sound-chart');if(previous)Plotly.purge(previous);
    root.replaceChildren();
    if(view==='matrix'){await confusionMatrix(root);return;}
    if(view==='identical'){
      const options=D.same.slice(0,12),select=node('select');select.setAttribute('aria-label','Select a recorded same-pronunciation substitution');
      options.forEach((r,i)=>{const o=node('option',r.ref_word+' → '+r.hyp_word);o.value=String(i);select.append(o);});select.value=String(selected);
      const label=node('label','Recorded substitution ','field');label.append(select);
      const pair=node('div',undefined,'sound-pair'),note=node('p',undefined,'micro');
      function render(){selected=N(select.value);const r=options[selected];pair.replaceChildren(...[['Reference',r.ref_word],['Whisper output',r.hyp_word]].map(([l,w])=>{
        const b=node('div'),t=node('div',undefined,'tokens');r.pronunciation.split(' ').forEach(p=>t.append(node('span',p,'token')));b.append(node('span',l,'micro'),node('strong',w),t);return b;}));
        note.textContent=integer(r.count)+' recorded occurrences · identical dictionary pronunciation';}
      select.addEventListener('change',render);
      const layout=node('div',undefined,'sound-layout'),left=node('div'),right=node('div');
      left.append(label,pair,note);
      const identical=D.distance.find(r=>r.category==='identical pronunciation');
      right.append(node('div',pct(identical.share),'big-number'),node('p','of analyzed word substitutions have identical dictionary pronunciations.'),node('p',integer(identical.count)+' substitutions · 95% interval '+pct(identical.ci_low)+'–'+pct(identical.ci_high),'micro'));
      layout.append(left,right);root.append(layout);render();
      set('sound-note','WER can count spelling variants and homophones as substitutions. Dictionary pronunciations are not direct measurements of the recorded audio.');
    }else{
      const left=node('div'),art=node('div',undefined,'sound-pair');
      for(const p of ['P','B']){const b=node('div');b.append(node('strong',p),node('span','Illustrative sound','micro'));art.append(b);}
      left.append(art,node('p','Same place and manner; different voicing. An illustration, not a measured P → B count.','micro'));
      const chart=node('div',undefined,'chart');chart.id='sound-chart';
      const layout=node('div',undefined,'sound-layout');layout.append(left,chart);root.append(layout);
      const keys=[['keep_manner','Same manner'],['keep_place','Same place'],['keep_voicing','Same voicing'],['differ_only_voicing','Only voicing differs']];
      const r=keys.map(([k,l])=>({...D.similarity.find(x=>x.property===k),label:l}));
      await plot('sound-chart',['observed','chance'].map((key,i)=>{const values=r.map(x=>100*N(x[key]));return {type:'bar',orientation:'h',name:i?'Chance':'Observed',y:r.map(x=>x.label),x:values,marker:{color:i?C.neutral:C.teal},error_x:errorBars(values,r.map(x=>100*N(x[i?'chance_ci_low':'obs_ci_low'])),r.map(x=>100*N(x[i?'chance_ci_high':'obs_ci_high']))),hovertemplate:'%{y}: %{x:.1f}%<extra>'+ (i?'Chance':'Observed')+'</extra>'};}),
        {barmode:'group',showlegend:true,legend:{orientation:'h',y:1.15},margin:{l:10,r:18,t:38,b:35},xaxis:{range:[0,60],ticksuffix:'%'},yaxis:{autorange:'reversed',showgrid:false}});
      set('sound-note','75,152 consonant-to-consonant substitutions. About 25% change only voicing vs 6% under the saved chance model. Same voicing alone is no more frequent than chance. These properties overlap and should not be added.');
    }
  }).start();
}
// Map the saved combined-summary rows by their exact labels, not their row order.
const predictionRows=[
  ['Guess the training median','Constant median guess',C.neutral],
  ['Correct transcript: length and word rarity','Reference: text',C.blue],
  ['+ share of words missing from the dictionary','+ dictionary coverage',C.blue],
  ['+ phonetic features (sounds, sound pairs, clusters)','+ phonetic features',C.blue],
  ["Whisper's confidence and clip length only (no reference)",'Confidence + duration',C.teal],
  ["Whisper's output text, confidence and clip length (no reference)",'+ output text',C.teal],
  ["Whisper's output plus the correct-transcript features",'Both sources',C.violet]
];
async function prediction(){
  const rows=predictionRows.map(([key,label,color])=>({...D.summary.find(r=>r.predictor.trim()===key),label,color}));
  const get=k=>D.practical.find(x=>x.model==='hist_gradient_boosting'&&x.config===k);
  const conf=get('confidence_only'),full=get('hypothesis_all');
  const paired=D.testComparisons.find(r=>r.model==='hist_gradient_boosting'&&r.first==='reference_text'&&r.second==='hypothesis_all');
  function review(){
    const k=$('triage-method').value,r=get(k),v=k==='random'?.1:N(r.triage_precision_top10);
    const layout=node('div',undefined,'review-layout'),left=node('div'),right=node('div');
    const grid=node('div',undefined,'review-grid');grid.setAttribute('aria-hidden','true');
    for(let i=0;i<100;i++)grid.append(node('div',undefined,'review-cell'+(i<Math.round(v*100)?' hit':'')));
    left.append(node('div',pct(v),'big-number'),node('p','of flagged clips actually belong to the worst 10%.'),node('p',(v/.1).toFixed(1)+'× the expected precision of random ranking.','micro'),node('p',k==='random'?'Expected precision under random ranking.':'95% speaker-bootstrap interval: '+pct(r.triage_ci_low)+'–'+pct(r.triage_ci_high)+'.','micro'));
    right.append(grid,node('p','100 illustrative flagged clips, scaled to observed precision; not individual test observations.','micro'));
    layout.append(left,right);$('triage-grid').replaceChildren(layout);
    set('prediction-note','A fixed review budget of 10%. Correct-transcript features are a research benchmark, not a deployment option. The confidence-only and full estimators have very similar observed precision.');
  }
  $('triage-method').addEventListener('change',review);
  await tabs('prediction-views',async view=>{
    const accuracy=view==='accuracy';$('triage-control').hidden=accuracy;$('prediction-plot').hidden=!accuracy;
    set('prediction-key',accuracy?'Reference-free MAE '+pp(rows[5].mae)+' pp vs '+pp(rows[2].mae)+' pp with correct-transcript features.':'Confidence + duration: '+pct(conf.triage_precision_top10)+' · Full reference-free estimator: '+pct(full.triage_precision_top10)+'.');
    if(!accuracy){review();return;}
    const v=rows.map(r=>100*N(r.mae)),lo=rows.map(r=>100*N(r.ci_low)),hi=rows.map(r=>100*N(r.ci_high));
    await plot('prediction-plot',[bars(rows.map(r=>r.label),v,rows.map(r=>r.color),lo,hi,2)],horizontal(Math.max(...hi)*1.12,'MAE (percentage points) · lower is better'));
    set('prediction-note','Same 2,939 test-other clips and 33 speakers; 95% speaker-bootstrap intervals. The paired MAE improvement is '+pp(paired.delta_mae)+' pp (95% CI '+pp(paired.delta_ci_low)+' to '+pp(paired.delta_ci_high)+'; p = '+N(paired.p_value).toFixed(4)+'). Individual interval overlap is not a paired significance test. The estimator underpredicts mean test WER.');
  }).start();
}
async function cross(){
  await tabs('cross-views',async pair=>{
    activePair=pair;
    const [a,b]=pair.split('|'),r=D.agreement.find(x=>x.model_a===a&&x.model_b===b),red=D.reduction.find(x=>x.from_model===a&&x.to_model===b),w=[a,b].map(m=>D.wer.find(x=>x.model===m));
    stats('cross-key',[['Corpus WER reduction',pct(red.relative_wer_reduction)],['Worst 10% overlap',pct(r.worst10_overlap)],['Clip rank correlation',N(r.clip_spearman).toFixed(2)]]);
    const v=w.map(x=>100*N(x.corpus_wer)),lo=w.map(x=>100*N(x.corpus_wer_ci_low)),hi=w.map(x=>100*N(x.corpus_wer_ci_high));
    await plot('cross-plot',[bars([a,b],v,[C.neutral,C.teal],lo,hi,1,'%')],horizontal(20,'Corpus WER (%)'));
    const meter=node('div',undefined,'meter-track'),fill=node('div',undefined,'meter-fill');fill.style.width=pct(r.worst10_overlap,3);
    meter.setAttribute('role','img');meter.setAttribute('aria-label',pct(r.worst10_overlap)+' overlap, compared with 10 percent chance');
    meter.append(fill,node('div',undefined,'meter-chance'),node('span','10% chance','meter-label'));
    $('overlap-meter').replaceChildren(node('h3','The hardest clips overlap'),meter,node('p',pct(r.worst10_overlap)+' of one model’s worst decile is also in the other model’s worst decile.','micro'));
    set('cross-note','Same 2,939 clips and 33 speakers; '+red.speakers_improved+' of '+red.speakers+' speakers improve. The overlap concerns clip ranks, not identical word errors. Corpus WER intervals resample speakers.');
    if(refreshPersistence)await refreshPersistence();
  }).start();
}
async function lab(){
  const map={'L -> L+C':'Lexical → + confusability','L -> L+S':'Lexical → + sounds','L+C -> L+C+S':'Confusability → + sounds','L+S -> L+C+S':'Sounds → + confusability','L+P -> L+S (extra)':'Phone count → sound identity'};
  const wordTab=tabs('lab-word-views',async g=>{
    const r=D.deltas.filter(x=>x.grouping===g&&x.model==='boosting'),v=r.map(x=>N(x.delta_log_loss)),lo=r.map(x=>N(x.ci_low)),hi=r.map(x=>N(x.ci_high));
    await plot('lab-word-plot',[{type:'scatter',mode:'markers',x:v,y:r.map(x=>map[x.comparison]||x.comparison),marker:{color:lo.map(x=>x>0?C.teal:C.neutral),size:9},error_x:errorBars(v,lo,hi),customdata:r.map((x,i)=>[lo[i],hi[i],pct(x.relative_to_control,2)]),hovertemplate:'%{y}<br>Δ log-loss %{x:.5f}<br>95% CI %{customdata[0]:.5f}–%{customdata[1]:.5f}<br>%{customdata[2]} relative improvement<extra></extra>'}],{xaxis:{title:{text:'Held-out log-loss reduction'},zeroline:true},yaxis:{autorange:'reversed',showgrid:false}});
    set('lab-word-note',g==='word_type'?'Unseen word types: each sound representation improves lexical controls slightly, but neither has a detectable additional gain beyond the other.':'Unseen speakers: word types can recur across folds. Gains are larger than with word-type holdouts.');
  });
  const estimationTab=tabs('lab-estimate-views',async stage=>{
    const source=D[stage+'Metrics'],r=source.filter(x=>x.model==='hist_gradient_boosting'||x.model==='median'||x.model==='mean');
    const names={median_constant:'Median baseline',mean_constant:'Mean baseline',reference_text:'Reference features',confidence_only:'Confidence + duration',hypothesis_text:'Output text only',hypothesis_all:'Full reference-free',upper_bound:'Combined'};
    const v=r.map(x=>100*N(x.mae)),lo=r.map(x=>100*N(x.mae_ci_low)),hi=r.map(x=>100*N(x.mae_ci_high));
    await plot('lab-estimate-plot',[bars(r.map(x=>names[x.config]||x.config),v,r.map(x=>x.config==='hypothesis_all'?C.teal:x.model==='median'||x.model==='mean'?C.neutral:C.blue),lo,hi,2)],horizontal(Math.max(...hi)*1.16,'MAE (percentage points)'));
    set('lab-estimate-note',stage==='test'?'Independent test, fixed gradient boosting configuration; no selection on test.':'Speaker-grouped out-of-fold development; intervals resample speakers.');
  });
  const crossTab=tabs('lab-cross-views',async view=>{
    if(view==='wer'){
      const r=D.wer,x=r.map(v=>100*N(v.corpus_wer));
      await plot('lab-cross-plot',[bars(r.map(x=>x.model),x,[C.neutral,C.blue,C.teal],r.map(x=>100*N(x.corpus_wer_ci_low)),r.map(x=>100*N(x.corpus_wer_ci_high)),1,'%')],horizontal(20,'Corpus WER (%)'));
    }else{
      const r=D.agreement,labels=r.map(x=>x.model_a+' / '+x.model_b);
      if(view==='rank')await plot('lab-cross-plot',[{type:'bar',orientation:'h',y:labels,x:r.map(x=>N(x.clip_spearman)),name:'Clip ranks',marker:{color:C.blue}},{type:'bar',orientation:'h',y:labels,x:r.map(x=>N(x.speaker_spearman)),name:'Speaker ranks',marker:{color:C.teal}}],{...horizontal(1,'Spearman correlation'),barmode:'group',showlegend:true,legend:{orientation:'h',y:1.1},margin:{l:8,r:20,t:35,b:45}});
      else await plot('lab-cross-plot',[bars(labels,r.map(x=>100*N(x.worst10_overlap)),C.teal,null,null,1,'%')],{...horizontal(100,'Worst 10% overlap (%)'),shapes:[{type:'line',x0:10,x1:10,yref:'paper',y0:0,y1:1,line:{color:C.muted,dash:'dot'}}]});
    }
    set('lab-cross-note',view==='overlap'?'Dashed line: 10% expected overlap by chance.':'Comparisons use the same independent test recordings and speakers.');
  });
  const areas={word:['word-evidence',wordTab],estimate:['estimation-evidence',estimationTab],cross:['model-evidence',crossTab]};
  const fromHash=Object.keys(areas).find(k=>'#'+areas[k][0]===location.hash)||'word';
  await tabs('lab-areas',async v=>{for(const [k,[id]] of Object.entries(areas))$(id).hidden=k!==v;await areas[v][1].start();},fromHash).start();
}
// Expanded evidence views. Each uses a saved table or a deterministic read-only
// projection of the released clip predictions; no fitting or test-set selection.
async function dataset(){
  const dev=D.devData[0],test=D.testData[0];
  stats('dataset-key',[['Development mean clip WER',pct(dev.mean_wer)],['Independent mean clip WER',pct(test.mean_wer)],['Independent speakers',integer(test.speakers)]]);
  await tabs('dataset-views',async view=>{
    if(view==='wer'){
      const traces=[['Development',D.devRanges,C.blue],['Independent test',D.testRanges,C.teal]].map(([name,r,color])=>{const n=r.reduce((a,b)=>a+N(b.clips),0);return {type:'bar',name,x:r.map(x=>x.wer_range),y:r.map(x=>100*N(x.clips)/n),customdata:r.map(x=>integer(x.clips)),marker:{color},hovertemplate:'%{x}<br>%{y:.2f}% of split<br>%{customdata} clips<extra>'+name+'</extra>'};});
      await plot('dataset-plot',traces,{barmode:'group',showlegend:true,legend:{orientation:'h',y:1.12},margin:{l:42,r:15,t:35,b:60},xaxis:{type:'category',title:{text:'Observed WER (proportion)'},tickangle:-18},yaxis:{title:{text:'Share of split (%)'},rangemode:'tozero'}});
      set('dataset-note','WER above 100% is valid when insertions are numerous. Independent data are harder on average; the share of error-free clips can also differ across splits. Hover to see exact counts.');
    }else{
      const traces=[['Development',D.devDuration,C.blue],['Independent test',D.testDuration,C.teal]].map(([name,r,color])=>{const n=r.reduce((a,b)=>a+N(b.count),0);return {type:'scatter',mode:'lines+markers',name,x:r.map(x=>(N(x.left)+N(x.right))/2),y:r.map(x=>100*N(x.count)/(n*(N(x.right)-N(x.left)))),customdata:r.map(x=>[N(x.left).toFixed(2),N(x.right).toFixed(2),integer(x.count)]),marker:{color,size:5},line:{color,width:2},hovertemplate:'%{customdata[0]}–%{customdata[1]} s<br>%{y:.2f}% per second<br>%{customdata[2]} clips<extra>'+name+'</extra>'};});
      await plot('dataset-plot',traces,{showlegend:true,legend:{orientation:'h',y:1.12},margin:{l:42,r:15,t:35,b:50},xaxis:{title:{text:'Clip duration (seconds; bin midpoint)'}},yaxis:{title:{text:'Density (% per second)'},rangemode:'tozero'}});
      set('dataset-note','Saved duration bins, normalized by the split size and bin width so different bin widths are comparable. Lines connect histogram-density estimates at bin midpoints.');
    }
  }).start();
}
const familyNames={ridge:'Ridge',random_forest:'Random forest',hist_gradient_boosting:'Gradient boosting',mlp:'Neural network'};
async function families(){
  const names=Object.keys(familyNames),labels=names.map(k=>familyNames[k]);
  await tabs('families-views',async view=>{
    if(view==='mae'){
      const r=D.devMetrics, configurations=[['text_coverage','Text + coverage',C.blue],['all','+ phonetics',C.teal]];
      const traces=configurations.map(([key,name,color])=>({type:'bar',name,x:labels,y:names.map(m=>100*N(r.find(v=>v.model===m&&v.feature_config===key).mae)),marker:{color},hovertemplate:'%{x}<br>%{y:.4f} pp MAE<extra>'+name+'</extra>'}));
      const baseline=100*N(r.find(v=>v.model==='median'&&v.feature_config==='constant').mae);
      await plot('families-plot',traces,{barmode:'group',showlegend:true,legend:{orientation:'h',y:1.12},margin:{l:50,r:15,t:38,b:60},xaxis:{tickangle:-12},yaxis:{title:{text:'Out-of-fold MAE (pp)'},rangemode:'tozero'},shapes:[{type:'line',xref:'paper',x0:0,x1:1,y0:baseline,y1:baseline,line:{color:C.muted,dash:'dot'}}],annotations:[{xref:'paper',x:.99,y:baseline,text:'Median guess',showarrow:false,yshift:9,xanchor:'right',font:{size:10,color:C.muted}}]});
      set('families-note','Five speaker-grouped development folds. Gradient boosting was chosen for the primary comparison. The baseline is the saved median guess. No test-set model selection is performed here.');
    }else{
      const r=names.map(m=>D.development.find(x=>x.control_model===m&&x.extended_config==='all')),v=r.map(x=>100*N(x.delta_mae)),lo=r.map(x=>100*N(x.delta_ci_low)),hi=r.map(x=>100*N(x.delta_ci_high));
      await plot('families-plot',[{type:'scatter',mode:'markers',x:v,y:labels,marker:{size:10,color:names.map(m=>m==='hist_gradient_boosting'?C.teal:C.blue)},error_x:errorBars(v,lo,hi),customdata:r.map((x,i)=>[lo[i],hi[i]]),hovertemplate:'%{y}<br>%{x:.4f} pp improvement<br>95% CI %{customdata[0]:.4f} to %{customdata[1]:.4f}<extra></extra>'}],{xaxis:{title:{text:'Paired MAE reduction (pp)'},zeroline:true},yaxis:{autorange:'reversed',showgrid:false}});
      set('families-note','Development-only contrasts with speaker-bootstrap intervals. Some weaker families gain slightly, but the best family has a near-zero increment. This is exploratory evidence; the fixed independent comparison is above.');
    }
  }).start();
}
const deltaNames={'L -> L+C':'Lexical → + confusability','L -> L+S':'Lexical → + sounds','L+C -> L+C+S':'Confusability → + sounds','L+S -> L+C+S':'Sounds → + confusability','L+P -> L+S (extra)':'Phone count → sound identity'};
async function generalize(){
  await tabs('generalize-views',async g=>{
    const r=D.deltas.filter(x=>x.grouping===g&&x.model==='boosting'),v=r.map(x=>N(x.delta_log_loss)),lo=r.map(x=>N(x.ci_low)),hi=r.map(x=>N(x.ci_high));
    const all=D.deltas.filter(x=>x.model==='boosting'),min=Math.min(0,...all.map(x=>N(x.ci_low))),max=Math.max(...all.map(x=>N(x.ci_high)));
    await plot('generalize-plot',[{type:'scatter',mode:'markers',x:v,y:r.map(x=>deltaNames[x.comparison]||x.comparison),marker:{size:10,color:lo.map(x=>x>0?C.teal:C.neutral)},error_x:errorBars(v,lo,hi),customdata:r.map((x,i)=>[lo[i],hi[i],pct(x.relative_to_control,2)]),hovertemplate:'%{y}<br>Δ log-loss %{x:.5f}<br>95% CI %{customdata[0]:.5f} to %{customdata[1]:.5f}<br>%{customdata[2]} relative improvement<extra></extra>'}],{xaxis:{title:{text:'Held-out log-loss reduction · positive is better'},range:[min-(max-min)*.08,max+(max-min)*.08],zeroline:true},yaxis:{autorange:'reversed',showgrid:false}});
    set('generalize-note',g==='word_type'?'Unseen words: both confusability and sound identity improve the lexical baseline modestly, but neither shows a detectable extra gain after including the other. L = lexical controls; C = confusability; S = sound identity; P = phone count.':'Unseen speakers: a word can recur in training and validation, so gains here can reflect word-specific patterns. The shared axis makes the two validation designs directly comparable.');
  }).start();
}
async function confusionMatrix(root){
  const chart=node('div',undefined,'chart matrix-chart');chart.id='sound-matrix';root.append(chart);
  const detail=node('p','Select a cell to inspect a recorded consonant substitution.','readout');root.append(detail);
  const r=D.consonantMatrix,phones=Object.keys(r[0]).filter(k=>k!==''),labels=r.map(x=>x['']);
  const counts=r.map(x=>phones.map(p=>N(x[p])));
  const shares=counts.map(row=>{const n=row.reduce((a,b)=>a+b,0);return row.map(v=>n?100*v/n:0);});
  await plot('sound-matrix',[{type:'heatmap',x:phones,y:labels,z:shares,customdata:counts,colorscale:[[0,'#111c2d'],[.25,'#265e70'],[1,C.teal]],colorbar:{title:{text:'Row %'},thickness:12},hovertemplate:'Reference %{y} → %{x}<br>%{customdata} substitutions<br>%{z:.1f}% of row<extra></extra>'}],{margin:{l:45,r:18,t:10,b:55},xaxis:{title:{text:'Hypothesis consonant'},tickangle:-45,side:'bottom'},yaxis:{title:{text:'Reference consonant'},autorange:'reversed'}});
  if(chart.on)chart.on('plotly_click',e=>{const q=e.points[0];detail.textContent=q.y+' → '+q.x+' · '+integer(q.customdata)+' observed substitutions · '+q.z.toFixed(1)+'% of substitutions away from '+q.y+' to another consonant.';});
  set('sound-note','Row-normalized observed consonant-to-consonant substitution counts. Each row is conditional on a consonant being substituted with another consonant, not a probability of error for all occurrences. Diagonal zeros are structural; the plot excludes correct recognitions.');
}
async function wordexamples(){
  await tabs('wordexamples-views',async view=>{
    const rate=view==='rate',r=(rate?D.topWords:D.topPairs).slice(0,12),labels=r.map(x=>rate?x.word:x.ref_word+' → '+x.hyp_word),values=r.map(x=>rate?100*N(x.rate):N(x.count));
    const traces=rate?[{type:'bar',orientation:'h',name:'Substitutions',y:labels,x:r.map(x=>100*N(x.substitutions)/N(x.n)),marker:{color:C.blue},hovertemplate:'%{y}<br>%{x:.1f}% substituted<extra></extra>'},{type:'bar',orientation:'h',name:'Deletions',y:labels,x:r.map(x=>100*N(x.deletions)/N(x.n)),marker:{color:C.violet},hovertemplate:'%{y}<br>%{x:.1f}% deleted<extra></extra>'}]:[bars(labels,values,C.teal,null,null,0)];
    await plot('wordexamples-plot',traces,{...horizontal(rate?105:Math.max(...values)*1.16,rate?'Share of reference-word occurrences (%)':'Recorded substitutions'),barmode:'stack',showlegend:rate,legend:{orientation:'h',y:1.08},margin:{l:10,r:20,t:rate?32:12,b:45}});
    function detail(i){const x=r[i];if(!x)return;set('wordexamples-detail',rate?x.word+' · '+integer(x.errors)+' errors / '+integer(x.n)+' occurrences ('+pct(x.rate)+'); '+integer(x.substitutions)+' substitutions, '+integer(x.deletions)+' deletions. Most frequent replacement: '+(x.top_substitution||'not saved')+' ('+integer(x.top_substitution_count)+' occurrences).':x.ref_word+' → '+x.hyp_word+' · '+integer(x.count)+' substitutions out of '+integer(x.word_occurrences)+' occurrences of the reference word ('+pct(x.share_of_word_occurrences,2)+').');}
    detail(0);const chart=$('wordexamples-plot');if(chart.removeAllListeners)chart.removeAllListeners('plotly_click');if(chart.on)chart.on('plotly_click',e=>detail(e.points[0].pointNumber));
    set('wordexamples-note',rate?'Highest saved word error rates (minimum 200 reference occurrences). Spelling conventions and names can produce high rates without demonstrating an acoustic failure. Hover or select a bar to see the breakdown.':'Most frequent substitution pairs by absolute count. Frequent words have more opportunities to be misrecognized; these are not ranked by conditional error probability.');
  }).start();
}
// Log1p preserves zeros and extreme WER values while preventing a few clips
// above 100% from compressing the entire cloud. Hover reports original WER.
const stretch=v=>Math.log1p(v), ticks=[0,.05,.1,.25,.5,1,2,3];
function groupedPoints(rows,a,b){
  const g=new Map();for(const r of rows){const key=r[1];if(!g.has(key))g.set(key,{id:key,n:0,a:0,b:0});const p=g.get(key);p.n++;p.a+=r[a];p.b+=r[b];}
  return [...g.values()].map(p=>({id:p.id,n:p.n,a:p.a/p.n,b:p.b/p.n}));
}
function scatterData(rows,a,b,group){return group?groupedPoints(rows,a,b):rows.map(r=>({id:r[0],a:r[a],b:r[b],n:1}));}
function scatterLayout(points,x,y){const max=Math.max(.1,...points.flatMap(r=>[r.a,r.b]))*1.05,limit=stretch(max),t=ticks.filter(v=>v<=max);const ax={range:[0,limit],tickvals:t.map(stretch),ticktext:t.map(v=>pct(v,0)),zeroline:false};return {xaxis:{...ax,title:{text:x}},yaxis:{...ax,title:{text:y}},margin:{l:55,r:25,t:12,b:52},shapes:[{type:'line',x0:0,x1:limit,y0:0,y1:limit,line:{color:C.muted,dash:'dot'}}]};}
function scatterTrace(points,group){return {type:'scatter',mode:'markers',x:points.map(r=>stretch(r.a)),y:points.map(r=>stretch(r.b)),customdata:points.map(r=>[r.id,pct(r.a,2),pct(r.b,2),integer(r.n)]),marker:{color:C.teal,size:group?9:5,opacity:group?.85:.26},hovertemplate:'%{customdata[0]}<br>x: %{customdata[1]} · y: %{customdata[2]}<br>%{customdata[3]} clips<extra></extra>'};}
async function diagnostic(){
  const r=D.practical.find(x=>x.model==='hist_gradient_boosting'&&x.config==='hypothesis_all'),m=D.testMetrics.find(x=>x.model==='hist_gradient_boosting'&&x.config==='hypothesis_all');
  stats('diagnostic-key',[['Clip Pearson r',N(m.pearson).toFixed(2)],['Speaker Pearson r',N(r.speaker_mean_pearson).toFixed(2)],['Mean predicted / actual',pct(r.mean_predicted_wer)+' / '+pct(r.mean_actual_wer)]]);
  await tabs('diagnostic-views',async view=>{
    const rows=D.clipData;
    if(view==='calibration'){
      const sorted=[...rows].sort((a,b)=>a[4]-b[4]),bins=Array.from({length:10},(_,i)=>sorted.slice(Math.floor(i*sorted.length/10),Math.floor((i+1)*sorted.length/10))),points=bins.map((b,i)=>({id:'Decile '+(i+1),n:b.length,a:b.reduce((s,r)=>s+r[4],0)/b.length,b:b.reduce((s,r)=>s+r[2],0)/b.length}));
      const max=Math.max(...points.flatMap(p=>[p.a,p.b]))*1.1;
      await plot('diagnostic-plot',[{type:'scatter',mode:'lines+markers',x:points.map(p=>100*p.a),y:points.map(p=>100*p.b),text:points.map(p=>p.id+' · '+p.n+' clips'),marker:{color:C.teal,size:8},line:{color:C.teal},hovertemplate:'%{text}<br>Mean predicted %{x:.1f}%<br>Mean actual %{y:.1f}%<extra></extra>'}],{xaxis:{title:{text:'Mean predicted WER (%)'},range:[0,100*max]},yaxis:{title:{text:'Mean actual WER (%)'},range:[0,100*max]},shapes:[{type:'line',x0:0,x1:100*max,y0:0,y1:100*max,line:{color:C.muted,dash:'dot'}}]});
      set('diagnostic-note','Descriptive reliability view: ten equal-count bins of the saved predictions, each showing mean predicted and actual WER. Points above the diagonal indicate underprediction. No recalibration or fitting occurs; values are computed from the saved rounded prediction export.');
    }else{
      const group=view==='speakers',points=scatterData(rows,4,2,group);
      await plot('diagnostic-plot',[scatterTrace(points,group)],scatterLayout(points,'Predicted WER','Actual WER'));
      set('diagnostic-note',(group?'Each point is a speaker (unweighted mean of their clips).':'Each point is a held-out recording. Overlapping points are translucent.')+' The dotted line is exact agreement. Axes use log(1 + WER) to keep extreme clips visible; hover shows original percentages.');
    }
  }).start();
}
let activePair='base.en|small.en',refreshPersistence=null;
async function persistence(){
  const indices={'tiny.en':5,'base.en':6,'small.en':7};let view='clips';
  async function render(){
    if(view==='transfer'){
      const labels=['tiny.en','base.en','small.en'],r=labels.map(m=>D.transfer.find(x=>x.model_size===m)),q=labels.map(m=>D.difficultyTransfer.find(x=>x.target_model===m));
      await plot('persistence-plot',[{type:'bar',name:'Median guess',x:labels,y:r.map(x=>100*N(x.median_baseline_mae)),marker:{color:C.neutral}},{type:'bar',name:'Correct-transcript model',x:labels,y:q.map(x=>100*N(x.mae)),marker:{color:C.blue}},{type:'bar',name:'Reference-free model',x:labels,y:r.map(x=>100*N(x.mae)),marker:{color:C.teal}}],{barmode:'group',showlegend:true,legend:{orientation:'h',y:1.13},margin:{l:45,r:12,t:40,b:45},yaxis:{title:{text:'MAE (percentage points)'},rangemode:'tozero'}});
      set('persistence-note','Exploratory transfer: the base.en-trained predictors are applied unchanged to the other model sizes. Compare with the median benchmark for each target. The correct-transcript predictor does not beat the median on small.en; the reference-free predictor does. Confidence may not be calibrated equivalently across sizes.');
    }else{
      const [a,b]=activePair.split('|'),group=view==='speakers',points=scatterData(D.clipData,indices[a],indices[b],group);
      await plot('persistence-plot',[scatterTrace(points,group)],scatterLayout(points,a+' WER',b+' WER'));
      set('persistence-note',(group?'Each point is a speaker; means are clip-weighted within that speaker.':'Each point is one matched test-other recording.')+' Below the diagonal: lower WER with '+b+'. Above: higher WER. Axes use log(1 + WER); original values appear on hover. No selection changes the fixed overlap result.');
    }
  }
  refreshPersistence=render;
  await tabs('persistence-views',async v=>{view=v;await render();}).start();
}

async function init(){
  const story=document.body.dataset.page==='story';
  const keys=story?['evaluation','development','devData','testData','frequency','density','odds','same','distance','similarity','summary','practical','wer','agreement','reduction','testComparisons','deltas','testMetrics','devRanges','testRanges','devDuration','testDuration','devMetrics','topWords','topPairs','consonantMatrix','transfer','difficultyTransfer']:['deltas','testMetrics','cvMetrics','wer','agreement'];
  await Promise.all(keys.map(async k=>{D[k]=await read(files[k]);}));
  if(story){
    const r=await fetch('cases.json',{cache:'no-cache'});if(!r.ok)throw Error('Case data missing');D.cases=await r.json();
    const clips=await fetch('clip_diagnostics.json',{cache:'no-cache'});if(!clips.ok)throw Error('Clip diagnostics missing; run the installer');D.clipData=await clips.json();
    wave();stats('hero-stats',[['Development clips',integer(D.devData[0].clips)],['Alphabetic word tokens',integer(D.frequency.reduce((s,r)=>s+N(r.n),0))],['Independent clips · 3 models',integer(D.testData[0].clips)]]);
    await Promise.all([cases(),dataset(),hypothesis(),families(),word(),generalize(),sounds(),wordexamples(),prediction(),diagnostic(),cross()]);
    await persistence();
  }else await lab();
  if(!$('release-status').classList.contains('error'))set('release-status','Phonetic Lab 2.1 · saved result tables loaded');
}
init().catch(fail);
