// Build a portable data bundle from completed, unedited benchmark logs.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out] = process.argv.slice(2)
const partial=process.argv.includes('--partial')
fs.mkdirSync(out,{recursive:true})
const read = path=>fs.readFileSync(base+'/'+path,'utf8')
const rows = path=>read(path).trim().split('\n').map(JSON.parse)
const write = (path,v)=>fs.writeFileSync(out+'/'+path,v)
const save = (path,v)=>write(path,JSON.stringify(v,null,2)+'\n')
const lines = arr=>arr.map(r=>JSON.stringify(r)+'\n').join('')
const sum = arr=>arr.reduce((a,b)=>a+b,0)
function med(arr){
  const v=[...arr].sort((a,b)=>a-b)
  assert(v.length && v.every(Number.isFinite))
  return (v[Math.floor((v.length-1)/2)]+v[Math.floor(v.length/2)])/2
}
const delta = ratios=>({median_pct:100*(med(ratios)-1),wins:ratios.filter(x=>x<1).length,n:ratios.length})
const stats = arr=>({n:arr.length,first_ms:med(arr.map(x=>x.ttft_ms)),ms:med(arr.map(x=>x.ms)),
  tps:med(arr.map(x=>x.decode_tps)),tokens:[...new Set(arr.map(x=>x.output_tokens))],
  drafts:sum(arr.map(x=>x.timings?.draft_n||0)),accepted:sum(arr.map(x=>x.timings?.draft_n_accepted||0))})
function check(arr,prompts) {
  for(const x of arr) {
    assert.equal(x.sha256,createHash('sha256').update(x.text).digest('hex'))
    assert(x.ms>x.ttft_ms && x.ttft_ms>0 && x.output_tokens>1 && x.text.length>0)
    assert(Math.abs(x.decode_tps-(x.output_tokens-1)*1000/(x.ms-x.ttft_ms))<1e-8)
    assert(x.prompt_length_match && x.prompt_tokens===prompts[x.task].tokens.length)
    assert(['length','stop'].includes(x.finish) && !x.timings?.cache_n)
    if(x.arm.startsWith('max-')) assert(x.prompt_ids_match && x.ids.length===x.output_tokens)
    if(x.arm.startsWith('mtp')) assert(x.timings.draft_n>0)
  }
}
const summary={}, requests=[]
const schedule = ['stock-bf16','native-bf16','max-bf16','max-serial-bf16','native-bf16-repeat']
if(fs.existsSync(base+'/schedule/max-bf16-repeat/max-bf16.jsonl'))
  schedule.push('max-serial-bf16-repeat','max-bf16-repeat')
if(!partial) assert.equal(schedule.length,7,'Missing reverse scheduler run')
const prompts = JSON.parse(read('schedule/stock-bf16/prompts.json'))
save('prompts.json',prompts)
let evidence=''
const bf=schedule.map(dir=>{
  const tag=dir.replace('-repeat',''), path='schedule/'+dir+'/'+tag
  const arr=rows(path+'.jsonl')
  assert.deepEqual(JSON.parse(read('schedule/'+dir+'/prompts.json')),prompts)
  assert(arr.every(r=>r.arm===tag && r.round===1))
  check(arr,prompts)
  assert.deepEqual(arr.map(x=>x.task),Object.keys(prompts))
  assert(arr.every(x=>x.output_tokens===32))
  requests.push(...arr.map(x=>({...x,experiment:'schedule',arm:dir})))
  if (tag.startsWith('max')) {
    const log=read(path+'.log')
    const pipeline=tag==='max-bf16'?'OverlapTextGenerationPipeline':'TextGenerationPipeline'
    assert(log.includes('pipeline             : '+pipeline))
    assert(/quantization_encoding +: bfloat16/.test(log) && /devices +: gpu\[0\]/.test(log))
    evidence+=log.split('\n').filter(l=>/pipeline +: |quantization_encoding +: |devices +: |startup total:/.test(l)).join('\n')+'\n'
  }
  return arr
})
summary.schedule=Object.fromEntries(schedule.map((dir,i)=>[dir,{...stats(bf[i]),matches:bf[i].filter((x,j)=>x.sha256===bf[0][j].sha256).length}]))
summary.overlap=delta(bf[2].map((x,i)=>x.ms/bf[3][i].ms))
summary.overlap.matches=bf[2].filter((x,i)=>x.sha256===bf[3][i].sha256).length
if(bf.length===7) {
  const on=bf[2].concat(bf[6]), off=bf[3].concat(bf[5])
  summary.overlap_reverse=delta(bf[6].map((x,i)=>x.ms/bf[5][i].ms))
  summary.overlap_both={...delta(on.map((x,i)=>x.ms/off[i].ms)),on:stats(on),off:stats(off),
    matches:on.filter((x,i)=>x.sha256===off[i].sha256).length}
}
const traces={}
function stages(arm,arr){
  const marks=[...read('profile/'+arm+'.log').matchAll(/LAB_STAGE (\[[0-9,-]+\])/g)].map(m=>JSON.parse(m[1]))
  // A prompt can have multiple prefill chunks. The first request is warm-up.
  const steps=[]
  let newRequest=false
  for (const [isPrompt,n,accepted,draft,target,trim,total] of marks) {
    if(isPrompt){newRequest=true;continue}
    if(newRequest){steps.push([]);newRequest=false}
    assert(target>0 && total>=draft+target+trim)
    steps.at(-1).push({n,accepted,draft,target,trim,total})
  }
  assert.equal(steps.shift().reduce((n,x)=>n+1+Math.max(x.accepted,0),0),7)
  assert.equal(steps.length,arr.length)
  arr.forEach((row,i)=>{
    const s=steps[i]
    const accepts=sum(s.map(x=>Math.max(0,x.accepted)))
    assert.equal(accepts,row.timings.draft_n_accepted??0)
    assert.equal(sum(s.map(x=>x.n-1)),row.timings.draft_n??0)
    assert.equal(s.length+accepts,row.output_tokens-1)
  })
  traces[arm]=steps
  const s=steps.flat(), total=sum(s.map(x=>x.total))
  const times=Object.fromEntries(['draft','target','trim'].map(k=>[k,100*sum(s.map(x=>x[k]))/total]))
  const verify=s.filter(x=>x.n===2), rollback=verify.filter(x=>x.accepted===0)
  return {steps:s.length,ms_per_output:total/1000/sum(arr.map(x=>x.output_tokens-1)),
    ...times,rest:100-times.draft-times.target-times.trim,
    verify_steps:verify.length,rejected_steps:rollback.length,
    verify_ms:verify.length?med(verify.map(x=>x.target))/1000:null,
    rejected_trim_us:rollback.length?med(rollback.map(x=>x.trim)):null,
    target_ms:med(s.map(x=>x.target))/1000}
}
for(const label of ['profile','groups','joined','holdout']) {
  if(partial && !fs.existsSync(base+'/'+label+'/requests.jsonl')) continue
  const arr=rows(label+'/requests.jsonl'), rendered=JSON.parse(read(label+'/prompts.json'))
  if(label!=='holdout') assert.deepEqual(rendered,prompts)
  else save('holdout-prompts.json',rendered)
  check(arr,rendered)
  requests.push(...arr.map(x=>({...x,experiment:label})))
  const byArm=Object.groupBy(arr,x=>x.arm)
  const expected=label==='profile'?['native-q4','mtp1-small-q4','mtp1-ext-q4']:
    label==='groups'?['native-q4','groups4-q4','groups8-q4']:['stock-q4','native-q4','joined-q4']
  assert.deepEqual(Object.keys(byArm).sort(),expected.sort())
  const ref=byArm['stock-q4']?'stock-q4':'native-q4'
  const refRows=byArm[ref]
  const key=x=>x.round+'-'+x.task
  assert.equal(new Set(refRows.map(key)).size,refRows.length)
  assert.equal(refRows.length,Math.max(...refRows.map(x=>x.round))*4)
  if(!partial) {
    assert.equal(arr.length,36)
    assert(arr.every(r=>r.output_tokens===(label==='holdout'?48:32)))
    for(const task of Object.keys(rendered)) {
      const order=arr.filter(x=>x.task===task)
      assert.equal(order.length,9)
      for(let pos=0;pos<3;pos++){
        assert.deepEqual(order.filter((_,i)=>i%3===pos).map(r=>r.arm).sort(),expected)
      }
    }
  }
  const arms={}
  for(const [arm,a] of Object.entries(byArm)) {
    assert.deepEqual(a.map(key),refRows.map(key))
    const pairs=a.map((x,j)=>({round:x.round,task:x.task,match:x.sha256===refRows[j].sha256,
      total:x.ms/refRows[j].ms,first:x.ttft_ms/refRows[j].ttft_ms,decode:x.decode_tps/refRows[j].decode_tps}))
    const record={...stats(a),matches:pairs.filter(p=>p.match).length,
      time:delta(pairs.map(p=>p.total)),first_pct:100*(med(pairs.map(p=>p.first))-1),
      tps_pct:100*(med(pairs.map(p=>p.decode))-1),pairs}
    if(label==='profile') record.stage=stages(arm,a)
    arms[arm]=record
    if(/^(groups|joined|mtp1-ext)/.test(arm)) {
      const log=read(label+'/'+arm+'.log')
      const markers=[...new Set(log.match(/LAB_(?:Q4_GROUPS active n=\d+|MV_EXT active n=\d+|JOIN layer=\d+ buffer=[^\s]+)/g))]
      if(arm==='mtp1-ext-q4') assert(markers.includes('LAB_MV_EXT active n=2'))
      if(arm.startsWith('groups')) assert(markers.includes('LAB_Q4_GROUPS active n='+arm[6]))
      if(arm==='joined-q4') assert.equal(new Set(markers.filter(x=>x.startsWith('LAB_JOIN')).map(x=>x.split(' ')[1])).size,32)
      evidence+=label+'/'+arm+'\n'+markers.join('\n')+'\n'
    }
  }
  if(arms['joined-q4'] && arms['native-q4']){
    const ja=byArm['joined-q4'], na=byArm['native-q4']
    arms['joined-q4'].vs_native=delta(ja.map((r,i)=>r.ms/na[i].ms))
  }
  if (label==='profile') {
    arms['mtp1-ext-q4'].vs_mtp=delta(byArm['mtp1-ext-q4'].map((r,i)=>r.ms/byArm['mtp1-small-q4'][i].ms))
    const plain=arms['native-q4'].stage.ms_per_output
    for (const arm of ['mtp1-small-q4','mtp1-ext-q4']) {
      const {stage,accepted}=arms[arm], outputs=stage.steps+accepted
      // Fixed work estimate. A different acceptance pattern could change step cost.
      stage.required_saving_ms_per_step=(stage.ms_per_output-plain)*outputs/stage.steps
      stage.break_even_accepts=Math.ceil(stage.ms_per_output*outputs/plain-stage.steps)
    }
  }
  if (label==='holdout') {
    const tasks=Object.keys(rendered), candidate=byArm['joined-q4']
    assert(candidate.length===12 && arr.length===36)
    for(const k of ['native-q4','stock-q4']) {
      const pairs=candidate.map((r,i)=>({task:r.task,match:r.sha256===byArm[k][i].sha256,ratio:r.ms/byArm[k][i].ms}))
      const byTask=Object.fromEntries(tasks.map(t=>[t,delta(pairs.filter(p=>p.task===t).map(p=>p.ratio))]))
      const stats=delta(pairs.map(p=>p.ratio))
      const passed=stats.wins>=10 && Object.values(byTask).every(t=>t.n===3 && t.median_pct<0) && pairs.every(p=>p.match)
      summary['gate_vs_'+k]={...stats,byTask,passed}
    }
  }
  summary[label]={ref,arms}
}
if(!partial || fs.existsSync(base+'/parity/joined.json')) {
  const snapshots=Object.fromEntries(['stock','native','groups4','groups8','joined'].map(n=>[n,JSON.parse(read('parity/'+n+'.json'))]))
  assert.equal(snapshots.stock.ids.length,16)
  assert.equal(snapshots.stock.input,240)
  for (const pos of ['prompt_snapshot','final_snapshot']) {
    const snap=snapshots.stock[pos]
    assert(snap.state_bytes>0)
    for (const k of ['logits_sha256','state_sha256']) assert.match(snap[k],/^[a-f0-9]{64}$/)
  }
  for(const r of Object.values(snapshots)) for(const k of ['input_sha256','ids','prompt_snapshot','final_snapshot'])
    assert.deepEqual(r[k],snapshots.stock[k])
  save('parity.json',snapshots)
}
save('summary.json',summary)
save('stages-us.json',traces)
write('requests.jsonl',lines(requests))
write('backends.txt',evidence)
console.log('Validated',requests.length,'requests')
