// Compare streamed requests within prompt and round. Validate the actual
// proposal counts independently of the budget requested by the policy.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out,...blocks]=process.argv.slice(2)
fs.mkdirSync(out,{recursive:true})
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
const json=f=>JSON.parse(read(f))
const lines=f=>read(f).split('\n').map(JSON.parse)
const save=(file,x)=>fs.writeFileSync(out+'/'+file+'.json',JSON.stringify(x,null,2)+'\n')
const sum=a=>a.reduce((x,y)=>x+y,0)
const median=a=>{
  assert(a.length && a.every(Number.isFinite))
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
const metrics=['ttft_ms','decode_tps','ms']
const stock='stock-fresh-q4',fixed='mtp3-kv-q4',adapt='mtp3-adaptive-q4'
const bf=['stock-bf16','max-bf16','mtp3-adaptive-bf16']
const first=[adapt,'mtp3-early-q4','mtp3-fused-q4','mtp3-chunk-q4']
const map=(keys,f)=>Object.fromEntries(keys.map(k=>[k,f(k)]))
function stats(rows){
  const result={n:rows.length,...map(metrics,k=>median(rows.map(r=>r[k])))}
  if(rows[0].arm.startsWith('mtp')){
    result.drafts=sum(rows.map(r=>r.timings.draft_n))
    result.accepted=sum(rows.map(r=>r.timings.draft_n_accepted))
    result.verifications=sum(rows.map(r=>r.output_tokens-1-r.timings.draft_n_accepted))
  }
  return result
}
function compare(rows,arm,reference){
  const changes=rows.filter(r=>r.arm===arm).map(r=>{
    const b=rows.find(b=>b.arm===reference&&b.task===r.task&&b.block===r.block&&b.round===r.round)
    assert(b && b.output_tokens===r.output_tokens && b.finish===r.finish)
    return {task:r.task,match:r.sha256===b.sha256,...map(metrics,k=>100*(r[k]/b[k]-1))}
  })
  const tasks=[...new Set(changes.map(c=>c.task))]
  return {arm,reference,n:changes.length,matches:changes.filter(c=>c.match).length,
    joint:changes.filter(c=>c.ttft_ms<0&&c.decode_tps>0).length,
    ...map(metrics,k=>{
      const direction=k==='decode_tps'?1:-1
      const values=changes.map(c=>c[k])
      const byTask=map(tasks,t=>median(changes.filter(c=>c.task===t).map(c=>c[k])))
      const omitted=tasks.map(t=>median(changes.filter(c=>c.task!==t).map(c=>c[k])))
      return {pct:median(values),wins:values.filter(v=>direction*v>0).length,byTask,
        leaveOneOut:[Math.min(...omitted),Math.max(...omitted)]}
    })}
}
function report(rows,arms){
  return {arms:map(arms,a=>stats(rows.filter(r=>r.arm===a))),
    pairs:arms.flatMap((a,i)=>arms.slice(0,i).map(b=>compare(rows,a,b)))}
}
function trace(block,arm,rows){
  const log=read(block+'/'+arm+'.log')
  assert(!log.includes('LAB_AIR unavailable'))
  const runs=log.split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(1)
  assert.equal(runs.length,rows.length+1,block+'/'+arm)
  const traces=runs.map((chunk,i)=>{
    const row=rows[i-1]
    const steps=[...chunk.matchAll(/LAB_BUDGET (\d+) (\d+) (\d+) (\d+)/g)].map(m=>m.slice(1).map(Number))
    assert.equal(steps[0][0],6,'history reset')
    const [,a,n]=chunk.match(/draft acceptance = [0-9.]+ \(\s*(\d+) accepted \/\s*(\d+) generated\)/)
    assert.equal(sum(steps.map(s=>s[3])),+n)
    let left=(row?.output_tokens??8)-1
    let accepted=0
    for(const [j,[history,full,limit,budget]] of steps.entries()){
      const recent=(history&3)+(history>>2)
      assert.equal(limit,Math.min(3,left-1))
      assert.equal(budget,Math.min(limit,full?(recent>=2?2:1):(recent>=3?3:recent>0?2:1)))
      const next=steps[j+1]?.[0]
      const kept=next===undefined?+a-accepted:next&3
      if(next!==undefined)assert.equal(next>>2,history&3)
      assert(kept>=0 && kept<=budget)
      accepted+=kept
      left-=1+kept
    }
    assert(left===0 || left===1)
    if(row){
      assert.equal(+a,row.timings.draft_n_accepted)
      assert.equal(+n,row.timings.draft_n)
    }
    const record={task:row?.task??'warm',round:row?.round??0,steps}
    const nPrompt=row?.prompt_tokens??rows[0].prompt_tokens
    if(arm==='mtp3-fused-q4'){
      const calls=[...chunk.matchAll(/LAB_FUSED (\w+) (\d+) (\S+)/g)]
      assert.equal(calls.length,64)
      assert.equal(new Set(calls.map(m=>m[3])).size,64)
      assert(calls.every(m=>+m[2]===nPrompt && m[1]===calls[0][1]))
      record.tile=calls[0][1]
      record.calls=calls.length
    }
    if(arm==='mtp3-early-q4')assert.equal(chunk.match(/LAB_FILL early/g)?.length,1)
    if(arm==='mtp3-chunk-q4')assert(chunk.includes('LAB_FIRST_CHUNK 64 '+nPrompt+'\n'))
    return record
  })
  const budgets=traces.slice(1).flatMap(t=>t.steps)
  return {widths:map([1,2,3],w=>budgets.filter(s=>s[3]===w).length),
    reduced:budgets.filter(s=>s[3]<s[2]).length,traces}
}
const raw=[],summary={},traces={},prompts={}
for(const block of blocks){
  const cross=block==='unseen'||block==='fused'
  const arms=block==='unseen'?[stock,fixed,adapt]:cross?first:bf
  const rounds=cross?arms.length:1
  const inputs=prompts[block]=json(block+'/prompts.json')
  const tasks=Object.keys(inputs)
  assert.equal(tasks.length,block==='fused'?4:12)
  if(block!=='fused')assert.deepEqual(inputs,prompts.forward??inputs)
  const rows=(cross?lines(block+'/requests.jsonl'):arms.flatMap(a=>lines(block+'/'+a+'.jsonl')))
    .map(r=>({block,...r}))
  assert.equal(rows.length,tasks.length*rounds*arms.length)
  for(const r of rows){
    assert(r.prompt_length_match && inputs[r.task].tokens.length===r.prompt_tokens)
    assert(r.finish==='length' && r.output_tokens===(block==='fused'?6:24))
    assert(r.text && r.sha256===createHash('sha256').update(r.text).digest('hex'))
    assert(r.ttft_ms>0 && r.ms>r.ttft_ms)
    assert(Math.abs(1000*(r.output_tokens-1)/(r.ms-r.ttft_ms)-r.decode_tps)<1e-7)
    if(r.arm==='max-bf16')assert(r.prompt_ids_match && r.ids.length===24)
    else assert.equal(r.timings.cache_n,0)
  }
  for(const task of tasks){
    const order=Array.from({length:rounds},(_,i)=>rows.filter(r=>r.task===task && r.round===i+1).map(r=>r.arm))
    for(const a of order)assert.deepEqual(a.toSorted(),arms.toSorted())
    if(cross)for(const a of arms)assert.equal(new Set(order.map(o=>o.indexOf(a))).size,rounds)
  }
  traces[block]={}
  for(const a of arms)if(a.includes('adaptive')||block==='fused')
    traces[block][a]=trace(block,a,rows.filter(r=>r.arm===a))
  raw.push(...rows)
  summary[block]=report(rows,arms)
  if(cross)summary[block].rounds=Array.from({length:rounds},(_,i)=>
    report(rows.filter(r=>r.round===i+1),arms))
}
if(summary.reverse && summary.forward){
  const rows=raw.filter(r=>bf.includes(r.arm))
  summary.bf16=report(rows,bf)
  const matching=rows.filter(r=>rows.some(b=>b.task===r.task && b.block===r.block &&
    b.arm===bf[1] && b.sha256===r.sha256) && rows.some(b=>b.task===r.task && b.block===r.block &&
    b.arm===bf[2] && b.sha256===r.sha256))
  summary.bf16.matchedMAX=compare(matching,bf[2],bf[1])
}
for(const [block,s] of Object.entries(summary))for(const p of s.pairs)
  console.log(block,p.arm,p.reference,p.matches+'/'+p.n,...metrics.map(k=>p[k].pct.toFixed(2)+'% ('+p[k].wins+')'),'joint',p.joint)
save('summary',summary)
save('policy',traces)
save('inputs',prompts)
fs.writeFileSync(out+'/requests.jsonl',raw.map(r=>JSON.stringify(r)).join('\n')+'\n')
