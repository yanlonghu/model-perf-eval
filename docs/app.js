'use strict';
async function requestAPI(route, body) {
  if (window.pagesRequest) return window.pagesRequest(route, body);
  const options = body === undefined ? {} : {
    method: 'POST', headers: {'Content-Type':'application/json'}, body
  };
  const response = await fetch(route, options);
  const result = await response.json();
  if (!response.ok) throw Error(result.error || '评估请求失败。');
  return result;
}
const $ = id => document.getElementById(id);
const batchFields = new Set(['requests_per_card', 'scan_max_requests', 'workload.batch']);
function formatBatch(value) {
  return Number.isFinite(value) ? 'bs-' + value : '—';
}
function parseBatch(text) {
  const value = Number(text.trim().replace(/^bs-/i, ''));
  if (!Number.isFinite(value) || value <= 0) throw Error('batch 须为正数，例如 bs-16 或 bs-0.125。');
  return value;
}
const fields = {
  theory: [['ep','专家并行 EP'],['attention_tp','Attention TP'],['requests_per_card','每卡并发请求数'],['context_tokens','上下文长度（token）'],['accepted_tokens_per_step','每步接受 token 数'],['scan_max_requests','扫描最大单卡并发']],
  measured: [['finance.utilization','全天可售利用率（0–1）'],['finance.rents_per_card_day','单卡日租金（元，JSON 数组）'],['hit_rates','输入缓存命中率（JSON 数组）']],
  glm: [['devices','硬件（JSON 数组）'],['context','输入长度（token）'],['output_tokens','输出长度（token）'],['tp','张量并行 TP（JSON 数组）'],['slo_ms','TPOT 目标毫秒数（JSON 数组）'],['draft.acceptance','草稿接受比例（0–1）']],
  transformer: [['workload.stage','阶段（decode / prefill）'],['workload.tp','张量并行 TP'],['workload.batch','模型实例 batch'],['workload.context','上下文长度（token）'],['model.layers','模型层数'],['hardware.effective_tflops','单卡有效算力（TFLOP/s）']],
  pipeline: [['prefill.cards','Prefill 卡数'],['decode.cards','Decode 卡数'],['input_tokens','每请求输入 token'],['output_tokens','每请求输出 token'],['input_cache_hit_rate','输入缓存命中率（0–1）'],['saleable_utilization','全天可售利用率（0–1）']]
};
const split = path => path.split('.');
const valueAt = (obj,path) => split(path).reduce((n,k) => n && n[k],obj);
function assign(obj,path,value) {
  const ks=split(path); let n=obj; for (const k of ks.slice(0,-1)) n=n[k]; n[ks.at(-1)]=value;
}
let presets=[], last=null, lastHtml='', key='result', mode='predict', revision=0, metadata=null;
let runningId=0, requested=false, savedDraftInputs=null;
let useDefaultBatches=true;
const strategyByModel=new Map();
function status(msg,err=false){$('status').textContent=msg;$('status').className=err?'error':'';}
function download(data,ext,name=key){
  const href=URL.createObjectURL(new Blob([data],{type:ext==='html'?'text/html;charset=utf-8':'application/json'}));
  const a=document.createElement('a');a.href=href;a.download=name+'.'+ext;a.click();setTimeout(()=>URL.revokeObjectURL(href),1500);
}
function dirty(){
  revision++;
  status('输入已更改，请重新运行。');
  if(last) {
    $('json').disabled=$('html').disabled=true;
    $('empty').hidden=false;
    $('empty').textContent='输入已更改，运行后显示新结果。';
    $('optimized-result').hidden=$('report').hidden=true;
  }
}
function fillQuick(config){
  $('quick').replaceChildren();
  for(const [path,label] of fields[config.kind]||[]){
    const value=valueAt(config,path);
    if(value===undefined || (value!==null && typeof value==='object' && !Array.isArray(value)))continue;
    const input=document.createElement('input'), l=document.createElement('label');
    input.id='f-'+path;l.htmlFor=input.id;l.textContent=label;input.autocomplete='off';
    const numeric=typeof value==='number';
    const batch=numeric && batchFields.has(path);
    if(numeric && !batch){input.type='number';input.step='any';}
    let previous=batch?formatBatch(value):Array.isArray(value)?JSON.stringify(value):value;
    input.value=previous;
    input.onchange=()=>{
      try{
        const cfg=JSON.parse($('editor').value);
        if(numeric && !batch && (input.value===''||!Number.isFinite(input.valueAsNumber)))throw Error('请输入有效数字');
        const next=batch?parseBatch(input.value):numeric?input.valueAsNumber:Array.isArray(value)?JSON.parse(input.value):input.value;
        if(Array.isArray(value)&&!Array.isArray(next))throw Error('请输入 JSON 数组');
        assign(cfg,path,next);$('editor').value=JSON.stringify(cfg,null,2);dirty();
        if(batch)input.value=formatBatch(next);
        previous=input.value;
      }catch(e){input.value=previous;status(e.message,true);}
    };
    $('quick').append(l,input);
  }
}
function setConfig(cfg){$('editor').value=JSON.stringify(cfg,null,2);fillQuick(cfg);dirty();}
function choose(){
  const p=presets.find(p=>p.id===$('preset').value);if(!p)return;
  key=p.id;setConfig(p.config);
}
$('editor').oninput=()=>{dirty();try{fillQuick(JSON.parse($('editor').value));}catch{ $('quick').replaceChildren(); }};
$('load').onclick=()=>$('file').click();
$('file').onchange=async()=>{try{const file=$('file').files[0];if(!file)return;const text=await file.text();const config=JSON.parse(text);
  if(!config || !config.kind || !config.title)throw Error('配置需包含 kind 和 title');
  if(!$('imported')){const opt=new Option('导入的配置','');opt.id='imported';$('preset').add(opt);}
  $('preset').value='';key='custom';setConfig(config);
}catch(e){status(e.message,true);}finally{$('file').value='';}};
$('save').onclick=()=>{try{download(JSON.stringify(JSON.parse($('editor').value),null,2),'json',key+'-config');}catch(e){status(e.message,true);}};
$('html').onclick=()=>download(lastHtml,'html');$('json').onclick=()=>download(JSON.stringify(last,null,2),'json');
$('second').onchange=()=>{dirty();$('run').firstChild.textContent=$('second').value?'对比两个场景 ':'运行评估 ';};
function setResultState(waitMessage){
  last=null;lastHtml='';
  $('json').disabled=$('html').disabled=true;
  $('empty').textContent=waitMessage;$('empty').hidden=false;
  $('optimized-result').hidden=$('report').hidden=true;
  $('condition').hidden=true;$('res-title').textContent=mode==='predict'?'性能预测':'评估结果';
  $('details-slot').replaceChildren();$('full-detail').open=false;
}
function setRunning(busy){
  requested=busy;
  $('predict').disabled=busy||!metadata;
  $('run').disabled=busy||!presets.length;
}
function option(entry){return new Option(entry.label||entry.value||entry,entry.value||entry);}
function stageValue(){return document.querySelector('[name=stage]:checked')?.value;}
function modelProfile(){
  return metadata.models.find(entry=>entry.value===$('model').value);
}
function availableStrategies(){
  const supported=modelProfile()?.speculations;
  return metadata.speculations.filter(entry=>!supported||supported.includes(entry.value));
}
function syncContext(){
  const max=modelProfile()?.max_context;
  const field=$('context'),hint=$('context-hint');
  hint.hidden=!Number.isSafeInteger(max);
  if(hint.hidden){field.removeAttribute('max');hint.textContent='';return;}
  const steps=$('draft-steps');
  const reserved=steps.disabled||!Number.isSafeInteger(steps.valueAsNumber)?0:Math.max(0,steps.valueAsNumber);
  const limit=Math.max(0,max-reserved);
  field.max=String(limit);
  hint.textContent=reserved
    ? '总窗口 '+max.toLocaleString('zh-CN')+' token，留出 '+reserved+' 个草稿位置，当前上下文上限 '+limit.toLocaleString('zh-CN')+'。'
    : '上下文上限 '+max.toLocaleString('zh-CN')+' token。';
}
function syncDraft(){
  const pre=stageValue()==='prefill';
  const model=$('model').value,profile=modelProfile(),strategy=$('speculation');
  const allowed=availableStrategies();
  const preferred=strategyByModel.get(model)??(strategy.disabled?'none':strategy.value);
  const chosen=allowed.some(entry=>entry.value===preferred)?preferred:'none';
  strategyByModel.set(model,chosen);
  strategy.replaceChildren(...allowed.map(option));
  strategy.value=pre?'none':chosen;
  strategy.disabled=pre;
  const active=!pre&&chosen!=='none';
  const acceptance=$('acceptance'),steps=$('draft-steps');
  if(!active&&!acceptance.disabled){
    savedDraftInputs={acceptance:acceptance.value,steps:steps.value};
    acceptance.value='';steps.value='';
  }else if(active&&acceptance.disabled&&savedDraftInputs){
    acceptance.value=savedDraftInputs.acceptance;steps.value=savedDraftInputs.steps;
  }
  for(const field of [acceptance,steps]){
    field.disabled=!active;field.required=active;
  }
  const maxSteps=active?profile?.max_draft_steps?.[chosen]:null;
  if(Number.isSafeInteger(maxSteps)){
    steps.max=String(maxSteps);
    if(steps.valueAsNumber>maxSteps)steps.value=steps.max;
  }else steps.removeAttribute('max');
  syncContext();
  $('target-name').textContent=pre?'首 token 延迟目标':'TPOT 目标';
  const notes=[];
  if(pre)notes.push('按冷输入估算首 token 时间和单卡输入吞吐。');
  else {
    if(allowed.length<metadata.speculations.length)notes.push('当前配方支持'+allowed.map(entry=>entry.label).join('、')+'。');
    if(Number.isSafeInteger(maxSteps))notes.push('每轮最多提出 '+maxSteps+' 个草稿 token。');
    const legacyProxy=['deepseek-v4.1-flash','glm-5.4'].includes(model)&&(chosen==='mtp'||chosen==='dflash'||(chosen==='dspark'&&model==='glm-5.4'));
    if(legacyProxy)notes.push('草稿结构按配方估算。');
    if(active)notes.push('接收概率是各位置在前序均命中时的通过率。');
  }
  const note=$('spec-note');note.textContent=notes.join(' ');note.hidden=!notes.length;
}
function defaults(){
  const c=metadata.defaults;
  $('model').value=c.model;$('hardware').value=c.hardware;$('cards').value=c.cards;$('context').value=c.context_tokens;
  document.querySelectorAll('[name=stage]').forEach(r=>{r.checked=r.value===c.stage;});
  $('speculation').disabled=false;$('speculation').value=c.speculation;
  $('acceptance').disabled=$('draft-steps').disabled=false;
  $('acceptance').value=c.acceptance*100;$('draft-steps').value=c.draft_steps;
  useDefaultBatches=true;syncBatchDefaults();$('latency-target').value=c.latency_target_ms??'';
  $('rent-8card').value=c.monthly_rent_8_cards??'';
  $('utilization').value=(c.utilization??0.5)*100;
  strategyByModel.clear();strategyByModel.set(c.model,c.speculation);savedDraftInputs=null;syncDraft();
}
function syncBatchDefaults(){
  const cards=$('cards').valueAsNumber;
  if(!useDefaultBatches||!Number.isSafeInteger(cards)||cards<1)return;
  // The built-in loads are powers of two. Keep the ones that yield whole requests.
  $('batches').value=metadata.defaults.batches.filter(b=>Number.isInteger(b*cards)).map(formatBatch).join(', ');
}
function configFromForm(){
  const chunks=$('batches').value.trim().split(/[,，;；\s]+/);
  const batches=chunks.map(parseBatch);
  // The server validates the exact decimal product with the physical card count.
  const stage=stageValue(),strategy=stage==='prefill'?'none':$('speculation').value;
  const target=$('latency-target').value===''?null:$('latency-target').valueAsNumber;
  if(target!==null&&!(target>0))throw Error('延迟目标须大于 0 ms。');
  const rent=$('rent-8card').value===''?null:$('rent-8card').valueAsNumber;
  const utilization=$('utilization').valueAsNumber/100;
  if(!(utilization>0&&utilization<=1))throw Error('全天可售利用率须大于 0%，最高为 100%。');
  return {...metadata.defaults,monthly_rent_8_cards:rent,utilization,model:$('model').value,hardware:$('hardware').value,stage,
    cards:$('cards').valueAsNumber,context_tokens:$('context').valueAsNumber,
    speculation:strategy,acceptance:strategy==='none'?0:$('acceptance').valueAsNumber/100,
    draft_steps:strategy==='none'?0:$('draft-steps').valueAsNumber,
    batch_scope:'per_card',batches:Array.from(new Set(batches)).sort((a,b)=>a-b),latency_target_ms:target};
}
const fmt = (n, digits=2) => Number.isFinite(n)?n.toLocaleString('zh-CN',{maximumFractionDigits:digits}):'—';
const fieldLabel = (options,value) => options.find(e=>(e.value??e)===value)?.label??value;
function showRecommendation(r,cfg,decode){
  const panel=$('best-point'),points=r.tables['扫描范围内的推荐运行点']||[];
  const point=cfg.latency_target_ms!=null?
    points.find(p=>p['选择依据']==='时延达标的最高吞吐'):
    points.find(p=>p['选择依据']==='扫描范围内最高吞吐');
  panel.replaceChildren();panel.hidden=true;
  if(!point){
    if(cfg.latency_target_ms!=null && r.tables['逐 batch 最优配置'].some(p=>p.status==='ok')){
      panel.textContent='本次扫描中，没有运行点达到 '+fmt(cfg.latency_target_ms)+' ms 延迟目标。';
      panel.hidden=false;
    }
    return;
  }
  const label=document.createElement('strong'), detail=document.createElement('span');
  label.textContent=point['选择依据']+' · '+fmt(point.tokens_per_s_per_card)+' token/s/卡';
  detail.textContent='单卡 batch '+formatBatch(point.batch_per_card)+' · 全局并发 '+formatBatch(point.global_batch)+' · '+(decode?'TPOT ':'TTFT ')+fmt(point.latency_ms,3)+' ms · EP '+point.ep+' / TP '+point.tp+' / DP '+point.dp+' · '+point.replicas+' 副本';
  if(decode&&Number.isFinite(point.user_tokens_per_s))detail.textContent+=' · 单用户 '+fmt(point.user_tokens_per_s)+' token/s';
  if(Number.isFinite(point.cost_cny_per_mtoken))detail.textContent+=' · '+fmt(point.cost_cny_per_mtoken,4)+' 元/百万'+(decode?'输出':'输入')+' token';
  panel.append(label,detail);panel.hidden=false;
}
function showPerformance(r,doc){
  const cfg=r.config||r.summary,decode=cfg.stage==='decode';
  const result= new DOMParser().parseFromString(doc,'text/html').querySelector('[data-optimizer-charts]');
  if(!result)throw Error('报告缺少 batch 性能曲线。');
  $('curves').replaceChildren(document.importNode(result,true));
  $('res-title').textContent=decode?'Decode 性能曲线':'Prefill 性能曲线';
  const strategy=fieldLabel(metadata.speculations,cfg.speculation);
  const specText=decode?(cfg.speculation==='none'?'关闭投机':strategy+' · 接收概率 '+fmt(cfg.acceptance*100)+'% · '+cfg.draft_steps+' 步'):'冷输入';
  $('condition').textContent=['理论预测',fieldLabel(metadata.models,cfg.model),cfg.cards+' × '+cfg.hardware,fmt(cfg.context_tokens)+' token',specText].join('  ·  ');
  $('condition').hidden=false;
  $('ep-latency-note').hidden=!['910B','H20','H200'].includes(cfg.hardware);
  $('batches').value=cfg.batches.map(formatBatch).join(', ');
  showRecommendation(r,cfg,decode);
  const rows=r.tables['逐 batch 最优配置'];
  $('feasible-count').textContent=rows.filter(p=>p.status==='ok').length+' / '+rows.length+' 个 batch 可行';
  const head=['单卡 batch','全局并发',decode?'TPOT (ms)':'TTFT (ms)'];
  if(decode)head.push('输出 token/s/用户');
  head.push(decode?'输出 token/s/卡':'输入 token/s/卡',decode?'元/百万输出 token':'元/百万输入 token','EP','TP','DP','副本数','使用卡数','预测结果');
  const tr=document.createElement('tr');
  for(const value of head){const th=document.createElement('th');th.textContent=value;th.scope='col';tr.append(th);}
  const table=$('winners');table.tHead.replaceChildren(tr);
  const lines=[];
  for(const p of rows){
    const ok=p.status==='ok';
    const statusText=ok?(p.slo_met===false?'超出延迟目标':p.slo_met===true?'满足延迟目标':'可行'):(p.status==='out_of_memory'?(Number.isFinite(p.peak_gb_per_rank)?'显存 '+fmt(p.peak_gb_per_rank,1)+' / '+fmt(p.budget_gb_per_rank,1)+' GB，超预算':'显存不足'):'无可行切分');
    const row=document.createElement('tr');
    const values=[formatBatch(p.batch_per_card),formatBatch(p.global_batch),fmt(p.latency_ms,3)];
    if(decode)values.push(fmt(p.user_tokens_per_s));
    values.push(fmt(p.tokens_per_s_per_card),fmt(p.cost_cny_per_mtoken,4),p.ep,p.tp,p.dp,p.replicas,p.used_cards,statusText);
    for(const [index,value] of values.entries()){
      const isStatus=index===values.length-1;
      const td=document.createElement('td');td.textContent=ok||index<2||isStatus?(value??'—'):'—';
      if(isStatus)td.className=ok&&p.slo_met!==false?'good':'bad';
      row.append(td);
    }
    lines.push(row);
  }
  table.tBodies[0].replaceChildren(...lines);
  $('empty').hidden=true;$('optimized-result').hidden=false;
}
async function run(){
  if(requested)return;
  const seq=++runningId,rev=revision,which=mode;
  setRunning(true);status(mode==='predict'?'正在比较各 batch 的并行切分…':'正在计算…');
  try{
    let bodyText,route='/api/run';
    if(mode==='predict'){
      const cfg=configFromForm();key=cfg.model+'-'+cfg.hardware+'-'+cfg.stage;bodyText=JSON.stringify(cfg);
    }else{
      const other=presets.find(p=>p.id===$('second').value);
      bodyText=other?'['+$('editor').value+','+JSON.stringify(other.config)+']':$('editor').value;
      if(other)route='/api/compare';
    }
    const out=await requestAPI(route,bodyText);if(seq!==runningId||rev!==revision||mode!==which)return;
    $('details-slot').replaceChildren();$('full-detail').open=false;
    if(which==='predict')showPerformance(out.report,out.html);
    else{$('report').srcdoc=out.html;$('report').hidden=false;$('empty').hidden=true;}
    last=out.report;lastHtml=out.html;$('json').disabled=$('html').disabled=false;
    status(which==='predict'?'预测完成。':'已完成。');
  }catch(e){
    if(seq===runningId&&rev===revision){status(e.message,true);if(!last){$('empty').textContent='请检查预测条件并重新运行。';$('empty').hidden=false;}}
  }finally{if(seq===runningId)setRunning(false);}
}
$('full-detail').ontoggle=()=>{
  if(!$('full-detail').open||$('details-slot').childElementCount||!lastHtml)return;
  const iframe=document.createElement('iframe');iframe.title='完整候选切分与预测报告';
  iframe.setAttribute('sandbox','allow-popups allow-popups-to-escape-sandbox');
  iframe.srcdoc=lastHtml;$('details-slot').append(iframe);
};
async function openMode(next){
  if(mode===next)return;
  mode=next;runningId++;revision++;setRunning(false);status('');
  const predict=next==='predict';
  $('prediction-form').hidden=!predict;$('history-form').hidden=predict;
  $('tab-predict').setAttribute('aria-pressed',String(predict));$('tab-history').setAttribute('aria-pressed',String(!predict));
  setResultState(predict?'正在搜索切分并计算性能…':'正在载入历史场景…');
  if(predict){if(metadata)await run();return;}
  try{
    if(!presets.length){
      presets=(await requestAPI('/api/examples')).filter(p=>p.config.kind!=='optimizer');
      if(!presets.length)throw Error('没有历史场景。');
      for(const p of presets){$('preset').add(new Option(p.title,p.id));$('second').add(new Option(p.title,p.id));}
      $('preset').value=presets.some(p=>p.id==='theory-910b-ep32')?'theory-910b-ep32':presets[0].id;
      $('preset').disabled=false;choose();
    }
    if(mode==='history'){setRunning(false);await run();}
  }catch(e){status(e.message,true);}
}
$('prediction-form').addEventListener('submit',e=>{e.preventDefault();run();});
$('config-inputs').addEventListener('input',dirty);
$('cards').addEventListener('input',syncBatchDefaults);
$('batches').addEventListener('input',()=>{useDefaultBatches=false;});
$('model').addEventListener('change',syncDraft);
$('stage').addEventListener('change',syncDraft);
$('speculation').addEventListener('change',()=>{strategyByModel.set($('model').value,$('speculation').value);syncDraft();});
$('draft-steps').addEventListener('input',syncContext);
$('reset-input').onclick=()=>{defaults();revision++;if(requested){runningId++;setRunning(false);}run();};
$('tab-predict').onclick=()=>openMode('predict');$('tab-history').onclick=()=>openMode('history');
$('run').onclick=run;$('preset').onchange=choose;
(async()=>{try{
  metadata=await requestAPI('/api/optimizer');
  for(const [id,choices] of [['model',metadata.models],['hardware',metadata.hardware]]){
    for(const entry of choices)$(id).add(option(entry));
  }
  for(const entry of metadata.stages){
    const lab=document.createElement('label'),r=document.createElement('input'),span=document.createElement('span');
    r.type='radio';r.name='stage';r.value=entry.value??entry;span.textContent=entry.label??entry;
    lab.append(r,span);$('stage').append(lab);
  }
  defaults();$('config-inputs').disabled=$('reset-input').disabled=false;
  if(mode==='predict'){setRunning(false);setResultState('正在搜索切分并计算性能…');await run();}
}catch(e){status(e.message,true);$('empty').textContent='预测参数加载失败，请刷新重试。';}})();
