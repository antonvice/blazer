// This diagnostic reads replay counts and is never used for throughput.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const [d,out]=process.argv.slice(2)
const log=readFileSync(d+'/halt.log','utf8').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(2)
const requests=readFileSync(d+'/halt.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x))
assert.equal(log.length,5)
assert.equal(requests.length,5)
const records=requests.map(({task,output_tokens,sha256,timings},i)=>{
  const rows=k=>[...log[i].matchAll(new RegExp(k+' (\\[[0-9,-]+\\])','g'))].map(m=>JSON.parse(m[1]))
  const counts=rows('SOLO_REPLAY')
  const steps=rows('SOLO_STEP').filter(s=>!s[1])
  const stages=rows('LAB_STAGE').filter(s=>!s[0])
  assert.equal(counts.length,steps.length)
  assert.equal(counts.length,stages.length)
  const passes=counts.map(([pos,layers,pending,keep],j)=>{
    const [p,,n,halted]=steps[j]
    assert(pos===p && n===stages[j][1] && layers===24 && pending>=0)
    if(halted)assert(n===1 && stages[j][3]===0 && stages[j][5]===0)
    return {pos,n,halted,pending,keep}
  })
  const tail=passes.filter(p=>p.halted)
  if(tail.length)assert(tail.every(p=>!p.keep) && tail.slice(1).every(p=>!p.pending))
  const result={task,output_tokens,sha256,drafted:timings.draft_n,accepted:timings.draft_n_accepted,
    after:tail.length,firstPending:tail[0]?.pending??null,laterPending:tail.slice(1).reduce((s,p)=>s+p.pending,0)}
  console.log(result)
  return {...result,passes}
})
assert(records.some(r=>r.after>1 && r.firstPending>0))
writeFileSync(out+'/replay.json',JSON.stringify(records)+'\n')
