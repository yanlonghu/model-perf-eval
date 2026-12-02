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
    $('hardware-result').hidden=$('optimized-result').hidden=$('report').hidden=true;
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
    if(numeric){input.type='number';input.step='any';}
    let previous=Array.isArray(value)?JSON.stringify(value):value;
    input.value=previous;
    input.onchange=()=>{
      try{
        const cfg=JSON.parse($('editor').value);
        if(numeric && (input.value===''||!Number.isFinite(input.valueAsNumber)))throw Error('请输入有效数字');
        const next=numeric?input.valueAsNumber:Array.isArray(value)?JSON.parse(input.value):input.value;
        if(Array.isArray(value)&&!Array.isArray(next))throw Error('请输入 JSON 数组');
        assign(cfg,path,next);$('editor').value=JSON.stringify(cfg,null,2);previous=input.value;dirty();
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
  $('hardware-result').hidden=$('optimized-result').hidden=$('report').hidden=true;
  $('condition').hidden=true;$('res-title').textContent=mode==='hardware'?'硬件性能与性价比对比':mode==='predict'?'性能预测':'评估结果';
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
function deviceRecipes(hardware=$('hardware').value){
  return metadata.execution.models[$('model').value]?.[hardware]??metadata.execution.default;
}
function configureSelect(id,labels,values,preferred){
  const select=typeof id==='string'?$(id):id;
  const selection=values.includes(preferred)?preferred:values[0];
  select.replaceChildren(...values.map(value=>new Option(labels[value],value)));
  select.value=selection;
  select.disabled=values.length===1;
}
function syncExecution(quant=$('quantization').value,mega=$('mega-kernel').value){
  const recipes=deviceRecipes();
  const recipe=setRecipeOptions(recipes,$('cards').valueAsNumber,$('quantization'),$('mega-kernel'),quant,mega);
  const note=$('execution-note');
  note.replaceChildren(document.createTextNode(recipe.note));
  if(recipe.source){
    const a=document.createElement('a');
    a.textContent='量化依据';a.href=recipe.source;a.target='_blank';a.rel='noopener noreferrer';
    note.append(' ',a);
  }
  $('official-decode').hidden=mode==='hardware'||!recipes.auto.official_decode;
}
function setRecipeOptions(recipes,cards,quant,mega,preferredQuant=quant.value,preferredMega=mega.value){
  const meta=metadata.execution;
  const formats=Object.keys(recipes).filter(key=>!recipes[key].min_cards||cards>=recipes[key].min_cards);
  configureSelect(quant,meta.quantization_labels,formats,preferredQuant);
  const recipe=recipes[quant.value];
  configureSelect(mega,meta.mega_labels,recipe.mega_kernels.filter(value=>value!=='on'||cards>1),preferredMega);
  return recipe;
}
function planNodes(){return Array.from($('extra-plans').children);}
const planField=(node,name)=>node.querySelector('[data-field="'+name+'"]');
function syncPlan(node){
  setRecipeOptions(deviceRecipes(planField(node,'hardware').value),planField(node,'cards').valueAsNumber,
    planField(node,'quantization'),planField(node,'mega_kernel'));
}
function activeRecipes(){
  const recipes=[deviceRecipes()[$('quantization').value]];
  if(mode==='hardware')for(const node of planNodes())
    recipes.push(deviceRecipes(planField(node,'hardware').value)[planField(node,'quantization').value]);
  return recipes;
}
function labelPlans(){
  const plans=planNodes();
  plans.forEach((node,i)=>{
    node.querySelector('h3').textContent='硬件方案 '+(i+2);
    const remove=node.querySelector('[data-remove]');
    remove.disabled=plans.length===1;
    remove.setAttribute('aria-label','移除硬件方案 '+(i+2));
  });
  $('add-plan').disabled=plans.length>=31;
}
function addPlan(){
  const plans=planNodes();
  if(plans.length>=31)return;
  const node=$('hardware-plan-template').content.firstElementChild.cloneNode(true);
  const hardware=planField(node,'hardware');
  hardware.replaceChildren(...metadata.hardware.map(option));
  const used=new Set([$('hardware').value,...plans.map(n=>planField(n,'hardware').value)]);
  const keepPrefix=stageValue()==='decode'&&$('shared-prefix').valueAsNumber>0;
  const preferred=keepPrefix?['950DT','GB200','GB300']:['910B','H20','GB200'];
  const choices=[...preferred,...metadata.hardware.map(e=>e.value)];
  hardware.value=choices.find(h=>!used.has(h))??$('hardware').value;
  planField(node,'cards').value=$('cards').value;
  $('extra-plans').append(node);syncPlan(node);labelPlans();
  node.addEventListener('change',e=>{
    if(e.target===hardware)planField(node,'monthly_rent_8_cards').value='';
    syncPlan(node);syncDraft();
  });
  planField(node,'cards').addEventListener('input',()=>{syncPlan(node);syncBatchDefaults();syncDraft();});
  node.querySelector('[data-remove]').onclick=()=>{
    node.remove();labelPlans();syncBatchDefaults();syncDraft();dirty();
  };
}
function comparisonConfigs(base){
  return [base,...planNodes().map(node=>{
    const price=planField(node,'monthly_rent_8_cards');
    return {...base,hardware:planField(node,'hardware').value,cards:planField(node,'cards').valueAsNumber,
      quantization:planField(node,'quantization').value,mega_kernel:planField(node,'mega_kernel').value,
      monthly_rent_8_cards:price.value===''?null:price.valueAsNumber};
  })];
}
function syncModeForm(){
  const compare=mode==='hardware';
  $('hardware-plans').hidden=$('hardware-plans').disabled=$('plan-one-title').hidden=!compare;
  $('predict').firstChild.textContent=compare?'运行硬件对比 ':'搜索最优切分并预测 ';
  if(!metadata)return;
  if(compare&&!planNodes().length)addPlan();
  planNodes().forEach(syncPlan);syncExecution();syncBatchDefaults();syncDraft();
}
$('add-plan').onclick=()=>{addPlan();syncBatchDefaults();syncDraft();dirty();};
function availableStrategies(){
  const supported=modelProfile()?.speculations;
  const recipes=activeRecipes();
  return metadata.speculations.filter(entry=>(!supported||supported.includes(entry.value))&&
    recipes.every(r=>!r?.speculations||r.speculations.includes(entry.value)));
}
function syncSharedPrefix(){
  const field=$('shared-prefix'),group=$('shared-prefix-field');
  group.hidden=stageValue()!=='decode'||!activeRecipes().every(r=>r?.shared_prefix);
  field.disabled=group.hidden;field.required=!group.hidden;
  if(group.hidden)field.value='0';
  const context=$('context').valueAsNumber;
  if(Number.isSafeInteger(context)&&context>0)field.max=String(context);
  else field.removeAttribute('max');
}
function syncContext(){
  syncSharedPrefix();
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
  const modes=active?(metadata.execution.acceptance_by_strategy[chosen]??['conditional']):['conditional'];
  configureSelect('acceptance-mode',metadata.execution.acceptance_labels,modes,$('acceptance-mode').value);
  $('acceptance-mode-field').hidden=modes.length<2;
  const meanAcceptance=$('acceptance-mode').value==='per_position';
  $('acceptance-label').textContent=meanAcceptance?'平均接受比例':'接收概率';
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
    if(active)notes.push(meanAcceptance
      ?'平均接受比例 = 已接受草稿数 ÷ 已提出草稿数。每步产出 = 1 + 步数 × 比例。'
      :'接收概率是各位置在前序均命中时的通过率。');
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
  $('shared-prefix').value=c.shared_prefix_tokens??0;
  syncExecution(c.quantization??'auto',c.mega_kernel??'auto');
  strategyByModel.clear();strategyByModel.set(c.model,c.speculation);savedDraftInputs=null;syncDraft();
  if(!$('acceptance-mode').disabled)$('acceptance-mode').value=c.acceptance_mode??'conditional';
  syncDraft();
}
function syncBatchDefaults(){
  const counts=[$('cards').valueAsNumber];
  if(mode==='hardware')counts.push(...planNodes().map(n=>planField(n,'cards').valueAsNumber));
  if(!useDefaultBatches||counts.some(cards=>!Number.isSafeInteger(cards)||cards<1))return;
  // The built-in loads are powers of two. Keep the ones that yield whole requests.
  $('batches').value=metadata.defaults.batches.filter(b=>counts.every(cards=>Number.isInteger(b*cards))).join(', ');
}
function configFromForm(){
  const chunks=$('batches').value.trim().split(/[,，;；\s]+/);
  const batches=chunks.map(n=>Number(n.replace(/^bs-/i,'')));
  if(batches.some(n=>!Number.isFinite(n)||n<=0))throw Error('单卡 batch 须为正数，多个值用逗号分隔。');
  // The server validates the exact decimal product with the physical card count.
  const stage=stageValue(),strategy=stage==='prefill'?'none':$('speculation').value;
  const prefix=$('shared-prefix').disabled?0:$('shared-prefix').valueAsNumber;
  if(!Number.isSafeInteger(prefix)||prefix<0||prefix>$('context').valueAsNumber)
    throw Error('请求间共享前缀须为 0 到上下文长度之间的整数。');
  const target=$('latency-target').value===''?null:$('latency-target').valueAsNumber;
  if(target!==null&&!(target>0))throw Error('延迟目标须大于 0 ms。');
  const rent=$('rent-8card').value===''?null:$('rent-8card').valueAsNumber;
  const utilization=$('utilization').valueAsNumber/100;
  if(!(utilization>0&&utilization<=1))throw Error('全天可售利用率须大于 0%，最高为 100%。');
  return {...metadata.defaults,monthly_rent_8_cards:rent,utilization,model:$('model').value,hardware:$('hardware').value,stage,
    cards:$('cards').valueAsNumber,context_tokens:$('context').valueAsNumber,shared_prefix_tokens:prefix,
    quantization:$('quantization').value,mega_kernel:$('mega-kernel').value,
    acceptance_mode:$('acceptance-mode').value,speculation:strategy,
    acceptance:strategy==='none'?0:$('acceptance').valueAsNumber/100,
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
  detail.textContent='单卡 batch '+point.batch_per_card+' · 全局并发 '+fmt(point.global_batch,0)+' · '+(decode?'TPOT ':'TTFT ')+fmt(point.latency_ms,3)+' ms · EP '+point.ep+' / TP '+point.tp+' / DP '+point.dp+' · '+point.replicas+' 副本';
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
  const execution=metadata.execution;
  const acceptanceLabel=execution.acceptance_labels[cfg.acceptance_mode??'conditional'];
  const specText=decode?(cfg.speculation==='none'?'关闭投机':strategy+' · '+acceptanceLabel+' '+fmt(cfg.acceptance*100)+'% · '+cfg.draft_steps+' 步'):'冷输入';
  const conditions=[fieldLabel(metadata.models,cfg.model),cfg.cards+' × '+cfg.hardware,fmt(cfg.context_tokens)+' token',specText];
  const hasRecipes=!!execution.models[cfg.model]?.[cfg.hardware];
  if(decode&&execution.models[cfg.model]?.[cfg.hardware]?.[cfg.quantization??'auto']?.shared_prefix)conditions.push('共享前缀 '+fmt(cfg.shared_prefix_tokens??0)+' token');
  if(hasRecipes)conditions.push('量化 '+execution.quantization_labels[cfg.quantization??'auto'],
    'MegaMoE '+execution.mega_labels[cfg.mega_kernel??'auto']);
  $('condition').textContent=conditions.join('  ·  ');
  $('condition').hidden=false;
  const epNote = $('ep-latency-note'), ep64 = r.summary.ep64_phase_floor_us;
  epNote.hidden = !(ep64 > 0)||cfg.quantization==='nvfp4';
  epNote.textContent = epNote.hidden ? '' :
    `每个 MoE 层的 Dispatch 和 Combine 分别计时。按每个副本的 EP 规模，EP64 每次至少 ${ep64} μs，EP128 每次至少 ${2 * ep64} μs。`;
  $('selection-note').textContent=cfg.quantization==='nvfp4'
    ?'每个副本使用 4 张 GB300，TP4、EP1、Attention DP1。Engram 由 CPU 承载，解析时延未计入主机查表与传输。'
    :'每个 batch 选显存预算内单卡吞吐最高的配置，吞吐分母包含全部预算卡。DP 为单个模型副本内的 Attention DP。';
  $('batches').value=cfg.batches.join(', ');
  showRecommendation(r,cfg,decode);
  const rows=r.tables['逐 batch 最优配置'];
  $('feasible-count').textContent=rows.filter(p=>p.status==='ok').length+' / '+rows.length+' 个 batch 可行';
  const head=['单卡 batch','全局并发',decode?'TPOT (ms)':'TTFT (ms)'];
  if(decode)head.push('输出 token/s/用户');
  head.push(decode?'输出 token/s/卡':'输入 token/s/卡',decode?'元/百万输出 token':'元/百万输入 token','EP','TP','DP','副本数','使用卡数');
  if(hasRecipes)head.push('路由专家量化','MegaMoE','预测依据');
  head.push('预测结果');
  const tr=document.createElement('tr');
  for(const value of head){const th=document.createElement('th');th.textContent=value;th.scope='col';tr.append(th);}
  const table=$('winners');table.tHead.replaceChildren(tr);
  const lines=[];
  for(const p of rows){
    const ok=p.status==='ok';
    const statusText=ok?(p.slo_met===false?'超出延迟目标':p.slo_met===true?'满足延迟目标':'可行'):(p.status==='out_of_memory'?(Number.isFinite(p.peak_gb_per_rank)?'显存 '+fmt(p.peak_gb_per_rank,1)+' / '+fmt(p.budget_gb_per_rank,1)+' GB，超预算':'显存不足'):'无可行切分');
    const row=document.createElement('tr');
    const values=[p.batch_per_card,fmt(p.global_batch,0),fmt(p.latency_ms,3)];
    if(decode)values.push(fmt(p.user_tokens_per_s));
    values.push(fmt(p.tokens_per_s_per_card),fmt(p.cost_cny_per_mtoken,4),p.ep,p.tp,p.dp,p.replicas,p.used_cards);
    if(hasRecipes)values.push(execution.quantization_labels[p.quantization_resolved??'auto'],
      execution.mega_labels[p.mega_kernel_resolved??'off'],execution.evidence_labels[p.evidence]);
    values.push(statusText);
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
    if(mode==='hardware'){
      const cfg=configFromForm();key=cfg.model+'-'+cfg.stage+'-hardware-comparison';
      route='/api/compare';bodyText=JSON.stringify(comparisonConfigs(cfg));
    }else if(mode==='predict'){
      const cfg=configFromForm();key=cfg.model+'-'+cfg.hardware+'-'+cfg.stage;bodyText=JSON.stringify(cfg);
    }else{
      const other=presets.find(p=>p.id===$('second').value);
      bodyText=other?'['+$('editor').value+','+JSON.stringify(other.config)+']':$('editor').value;
      if(other)route='/api/compare';
    }
    const out=await requestAPI(route,bodyText);if(seq!==runningId||rev!==revision||mode!==which)return;
    $('details-slot').replaceChildren();$('full-detail').open=false;
    if(which==='predict')showPerformance(out.report,out.html);
    else if(which==='hardware'){
      const view=new DOMParser().parseFromString(out.html,'text/html').querySelector('[data-hardware-comparison]');
      if(!view)throw Error('请检查各组的评估条件与单卡 batch 是否一致。');
      $('hardware-result').replaceChildren(document.importNode(view,true));
      $('hardware-result').hidden=false;$('empty').hidden=true;
      $('res-title').textContent=out.report.title;
    }else{$('report').srcdoc=out.html;$('report').hidden=false;$('empty').hidden=true;}
    last=out.report;lastHtml=out.html;$('json').disabled=$('html').disabled=false;
    status(which==='hardware'?'硬件对比完成。':which==='predict'?'预测完成。':'已完成。');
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
  const prediction=next!=='history';
  $('prediction-form').hidden=!prediction;$('history-form').hidden=prediction;
  for(const name of ['predict','hardware','history'])$('tab-'+name).setAttribute('aria-pressed',String(next===name));
  setResultState(prediction?'正在搜索切分并计算性能…':'正在载入历史场景…');
  if(prediction){syncModeForm();if(metadata)await run();return;}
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
$('cards').addEventListener('input',()=>{syncBatchDefaults();syncExecution();syncDraft();});
$('batches').addEventListener('input',()=>{useDefaultBatches=false;});
for(const id of ['model','hardware','quantization']){
  $(id).addEventListener('change',()=>{
    if(mode==='hardware'&&id==='hardware')$('rent-8card').value='';
    if(id==='model')planNodes().forEach(syncPlan);
    syncExecution();syncDraft();
  });
}
$('acceptance-mode').addEventListener('change',syncDraft);
$('official-decode').onclick=()=>{
  const p=metadata.execution.official_decode_preset;
  $('cards').value=p.cards;$('context').value=p.context_tokens;$('shared-prefix').value=p.shared_prefix_tokens;
  document.querySelectorAll('[name=stage]').forEach(r=>{r.checked=r.value===p.stage;});
  syncExecution(p.quantization,p.mega_kernel);
  strategyByModel.set($('model').value,p.speculation);syncDraft();
  $('acceptance-mode').value=p.acceptance_mode;$('acceptance').value=p.acceptance*100;
  $('draft-steps').value=p.draft_steps;syncDraft();
  useDefaultBatches=false;$('batches').value=p.batches.join(', ');$('latency-target').value='';
  dirty();
  status('已载入 64 卡、128K 上下文（共享 124K 前缀）、DSpark 3 步、平均接受比例 75%。运行后可对照固定 EP64 参照与搜索结果。');
};
$('stage').addEventListener('change',syncDraft);
$('speculation').addEventListener('change',()=>{strategyByModel.set($('model').value,$('speculation').value);syncDraft();});
$('draft-steps').addEventListener('input',syncContext);
$('context').addEventListener('input',syncSharedPrefix);
$('reset-input').onclick=()=>{$('extra-plans').replaceChildren();defaults();syncModeForm();revision++;if(requested){runningId++;setRunning(false);}run();};
$('tab-hardware').onclick=()=>openMode('hardware');$('tab-predict').onclick=()=>openMode('predict');$('tab-history').onclick=()=>openMode('history');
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
  if(mode==='predict'&&new URLSearchParams(location.search).get('view')==='hardware'){await openMode('hardware');return;}
  if(mode!=='history'){syncModeForm();setRunning(false);setResultState('正在搜索切分并计算性能…');await run();}
}catch(e){status(e.message,true);$('empty').textContent='预测参数加载失败，请刷新重试。';}})();
