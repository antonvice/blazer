// Freeze the server candidate on old chats, then validate and summarize the
// two precision-matched streams independently. Times are in milliseconds.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out,phase]=process.argv.slice(2)
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
const save=(f,x)=>fs.writeFileSync(out+'/'+f+'.json',JSON.stringify(x,null,2)+'\n')
const result=f=>JSON.parse(fs.readFileSync(out+'/'+f+'.json'))
const lines=f=>read(f).split('\n').map(JSON.parse)
const hash=s=>createHash('sha256').update(s).digest('hex')
const sum=a=>a.reduce((s,n)=>s+n,0)
const map=(keys,fn)=>Object.fromEntries(keys.map(k=>[k,fn(k)]))
function median(x){
  assert(x.length && x.every(Number.isFinite))
  const a=x.toSorted((a,b)=>a-b)
  return (a[(a.length-1)>>1]+a[a.length>>1])/2
}
const stock='stock-fresh-q4',fixed='mtp3-kv-q4',candidate='mtp3-four-q4'
const stockMtp='mtp3-stock-q4'
const head='mtp3-head4-q4',ffn='mtp3-ffn4-q4',max='max-bf16',bf='mtp3-compact-bf16'
const metrics=['ttft_ms','decode_tps','ms']
const held=JSON.parse(read('render/prompts.json'))
const names=Object.keys(held)
assert.equal(names.length,30)
assert.equal(new Set(names.map(k=>held[k].prompt)).size,30)
assert.deepEqual(names,Object.keys(result('prompts')))
for(const k of names){
  const input=held[k],content=result('prompts')[k][0].content
  assert(input.prompt.includes(content) && input.tokens.length>=512 && input.tokens.length+128<=4096)
}
function validate(rows,inputs,arms,rounds,cap){
  const keys=Object.keys(inputs)
  assert.equal(rows.length,keys.length*arms.length*rounds)
  for(const r of rows){
    assert(arms.includes(r.arm) && Object.hasOwn(inputs,r.task))
    assert.equal(r.prompt_tokens,inputs[r.task].tokens.length)
    assert(r.prompt_length_match && r.ms>r.ttft_ms && r.ttft_ms>0)
    assert.equal(hash(r.text),r.sha256)
    assert.equal(r.output_tokens,cap)
    assert.equal(r.finish,'length')
    assert(Math.abs((cap-1)*1000/(r.ms-r.ttft_ms)-r.decode_tps)<1e-7)
    if(r.arm===max){
      assert.equal(r.prompt_ids_match,true)
      assert.equal(r.ids.length,cap)
    }else{
      assert.equal(r.timings.cache_n,0)
      if(r.arm.startsWith('mtp'))assert(r.timings.draft_n>0)
    }
  }
  for(const k of keys)for(let n=1;n<=rounds;n++){
    const triplet=rows.filter(r=>r.task===k&&r.round===n)
    assert.deepEqual(triplet.map(r=>r.arm).sort(),arms.toSorted())
    if(arms.length>1)triplet.forEach((r,j)=>r.position=j+1)
  }
}
function stages(dir,rows,arm,mode){
  const log=read(dir+'/'+arm+'.log')
  assert(!log.includes('LAB_AIR unavailable') && log.includes('LAB_CATCHUP rows=4'))
  const chunks=log.split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(2)
  const group=rows.filter(r=>r.arm===arm)
  assert.equal(chunks.length,group.length)
  return group.map((r,i)=>{
    const hits=[...chunks[i].matchAll(/^LAB_V4 (\w+) (\S+)/gm)]
    const all=[...chunks[i].matchAll(/LAB_STAGE (\[[0-9,-]+\])/g)].map(m=>JSON.parse(m[1]))
    const decode=all.filter(a=>!a[0]),full=decode.filter(a=>a[1]===4)
    assert(full.length && all.every(([,n,,draft,target,trim,total])=>n>0&&target>0&&total>=draft+target+trim))
    assert.equal(sum(all.filter(a=>a[0]).map(a=>a[1])),r.prompt_tokens)
    assert.equal(sum(decode.map(a=>a[1]-1)),r.timings.draft_n)
    assert.equal(sum(decode.map(a=>Math.max(0,a[2]))),r.timings.draft_n_accepted)
    assert.equal(decode.length+r.timings.draft_n_accepted,r.output_tokens-1)
    assert(decode.every(([,n,a])=>n>=1&&n<=4&&(n===1?a===-1:a>=0&&a<n)))
    assert.equal(hits.length,mode?full.length:0)
    assert(hits.every(m=>m[1]===mode && m[2]===(mode.startsWith('ffn')?'ffn_swiglu-0':'result_output')))
    r.four_ms=median(full.map(a=>a[4]))/1000
    r.full=full.length
    r.draft_ms=sum(decode.map(a=>a[3]))/1000
    r.verify_ms=sum(decode.map(a=>a[4]))/1000
    const fallback=chunks[i].match(/(\d+) of (\d+) (prompt|generated) tokens outside the draft head subset, drafting with the full head/)
    r.fullHead=fallback?{outside:+fallback[1],tokens:+fallback[2],phase:fallback[3]}:null
    r.pattern=hash(JSON.stringify(decode.map(a=>a.slice(1,3))))
    return {task:r.task,round:r.round,mode,dispatchMarkers:hits.length,steps:all}
  })
}
function summary(rows){
  const m=rows[0].four_ms?[...metrics,'four_ms','draft_ms','verify_ms']:metrics
  return {n:rows.length, ...map(m,k=>median(rows.map(r=>r[k]))),
    total_ms:sum(rows.map(r=>r.ms)),pooled:sum(rows.map(r=>r.output_tokens-1))*1000/sum(rows.map(r=>r.ms-r.ttft_ms)),
    drafts:sum(rows.map(r=>r.timings?.draft_n||0)),accepted:sum(rows.map(r=>r.timings?.draft_n_accepted||0)),
    ...(rows[0].four_ms?{passes:sum(rows.map(r=>r.full)),fallbacks:rows.filter(r=>r.fullHead).length}:{})}
}
function compare(rows,a,b){
  const m=a!==bf && b===fixed?[...metrics,'four_ms','draft_ms','verify_ms']:metrics
  const pairs=rows.filter(r=>r.arm===a).map(r=>{
    const ref=rows.find(s=>s.arm===b&&s.task===r.task&&s.round===r.round)
    assert(ref && ref.output_tokens===r.output_tokens && ref.prompt_tokens===r.prompt_tokens)
    return {task:r.task,round:r.round,match:r.sha256===ref.sha256,
      ...(ref.pattern?{sameSteps:r.pattern===ref.pattern}:{}),
      ...map(m,k=>100*(r[k]/ref[k]-1))}
  })
  const summarize=group=>({n:group.length,matches:group.filter(p=>p.match).length,
    both:group.filter(p=>p.ttft_ms<0&&p.decode_tps>0).length,
    ...map(m,k=>({pct:median(group.map(p=>p[k])),
      wins:group.filter(p=>k==='decode_tps'?p[k]>0:p[k]<0).length}))})
  const result={...summarize(pairs),pairs}
  const exact=pairs.filter(p=>p.match)
  if(exact.length)result.exactOnly=summarize(exact)
  if(pairs[0].sameSteps!==undefined){
    const same=pairs.filter(p=>p.sameSteps)
    result.sameSteps=same.length?summarize(same):null
  }
  if(pairs.length===30){
    const types=[...new Set(names.map(k=>k.split('_')[0]))]
    result.byType=map(types,t=>summarize(pairs.filter(p=>p.task.startsWith(t+'_'))))
    result.byHalf=[summarize(pairs.slice(0,15)),summarize(pairs.slice(15))]
    result.omitType=map(types,t=>summarize(pairs.filter(p=>!p.task.startsWith(t+'_'))).ms.pct)
  }
  console.log(a,'vs',b,result.matches+'/'+result.n,...m.map(k=>result[k].pct.toFixed(2)+'% ('+result[k].wins+')'))
  return result
}
const q4=(calibration)=>{
  const dir=calibration?'calibrate':'test',rows=lines(dir+'/requests.jsonl')
  const inputs=JSON.parse(read(dir+'/prompts.json'))
  const arms=calibration?[fixed,head,ffn]:[stock,fixed,candidate,stockMtp]
  validate(rows,inputs,arms,calibration?3:1,calibration?32:128)
  const kernels=result('operators')
  const modes=calibration?{[head]:kernels.head.selected,[ffn]:kernels.ffn.selected}:
    {[candidate]:result('calibration').choice}
  const traces=map(arms.filter(a=>a!==stock&&a!==stockMtp),a=>stages(dir,rows,a,modes[a]??null))
  const data=map(arms,a=>summary(rows.filter(r=>r.arm===a)))
  if(calibration){
    assert.deepEqual(Object.keys(inputs),['dinner','followup','explain','writing'])
    const scores=map([head,ffn],a=>compare(rows,a,fixed))
    // Always test one challenger, even if both are slower on old prompts.
    const eligible=[head,ffn].filter(a=>scores[a].matches===12&&scores[a].pairs.every(p=>p.sameSteps))
    assert(eligible.length,'No candidate preserves the short calibration replies and draft pattern')
    const winner=eligible.sort((a,b)=>scores[a].four_ms.pct-scores[b].four_ms.pct)[0]
    save('calibration',{choice:modes[winner],data,scores,rows,traces})
    return
  }
  assert.deepEqual(inputs,held)
  const counts={}
  for(const task of names){
    const key=rows.filter(r=>r.task===task).map(r=>r.arm).join('/')
    counts[key]=(counts[key]??0)+1
  }
  assert.equal(Object.keys(counts).length,24)
  assert(Object.values(counts).every(n=>n===1||n===2))
  for(const a of arms){
    const group=rows.filter(r=>r.arm===a)
    for(let p=1;p<=4;p++)assert([7,8].includes(group.filter(r=>r.position===p).length))
    for(const b of arms)if(a!==b)
      assert.equal(group.filter(r=>r.position<rows.find(s=>s.task===r.task&&s.arm===b).position).length,15)
  }
  save('stages',traces)
  const tasks=[...new Set(names.map(k=>k.split('_')[0]))]
  const existingByTask=map(tasks,t=>summary(rows.filter(r=>r.arm===fixed&&r.task.startsWith(t+'_'))))
  const current=compare(rows,fixed,stock)
  const byHead={}
  for(const full of [false,true]){
    const group=rows.filter(r=>r.arm===fixed&&!!r.fullHead===full)
    if(!group.length)continue
    const times=group.map(r=>current.pairs.find(p=>p.task===r.task).ms)
    byHead[full?'fallback':'compact']={...summary(group),wins:times.filter(x=>x<0).length,delta_ms_pct:median(times)}
  }
  return {rows,stats:{choice:modes[candidate],counts,data,existingByTask,byHead,current,
    challenger:compare(rows,candidate,stock),kernel:compare(rows,candidate,fixed),
    stockMtp:compare(rows,stockMtp,stock),sameDepth:compare(rows,candidate,stockMtp),existingMtp:compare(rows,fixed,stockMtp)}}
}
function bf16(){
  const rows=[]
  for(let i=0;i<2;i++){
    const d='bf'+i,inputs=JSON.parse(read(d+'/prompts.json'))
    assert.deepEqual(inputs,Object.fromEntries(Object.entries(held).slice(i*15,i*15+15)))
    for(const a of [bf,max]){
      const group=lines(d+'/'+a+'.jsonl')
      validate(group,inputs,[a],1,128)
      assert.deepEqual(group.map(r=>r.task),Object.keys(inputs))
      rows.push(...group)
    }
  }
  return {rows,stats:{data:map([bf,max],a=>summary(rows.filter(r=>r.arm===a))),matched:compare(rows,bf,max)}}
}
if(phase==='calibrate')q4(true)
else if(phase==='bf')save('bf',bf16().stats)
else if(phase==='final'){
  const a=q4(false),b=bf16()
  save('summary',{q4:a.stats,bf:b.stats})
  save('inputs',held)
  fs.writeFileSync(out+'/requests.jsonl',[...a.rows,...b.rows].map(r=>JSON.stringify(r)).join('\n')+'\n')
}else throw Error('Expected calibrate, bf or final')
