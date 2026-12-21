// The smart path retains prompt hidden states. Only single-token target
// steps are eligible, including its three cost probes.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const [d,results]=process.argv.slice(2)
const read=p=>readFileSync(p,'utf8')
const plain=JSON.parse(read(results+'/profile.json')).plain
const request=JSON.parse(read(d+'/mojo-halt.jsonl'))
const log=read(d+'/mojo-halt.log').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).at(-1)
assert(!log.includes('LAB_AIR unavailable'))
const passes=[]
let hits=[],last=0
for(const m of log.matchAll(/SOLO_STEP (\[[0-9,-]+\])/g)){
  const step=JSON.parse(m[1])
  const launches=log.slice(last,m.index).matchAll(/LAB_AIR dispatch blk\.(\d+)\.ffn_gate\.weight/g)
  const layers=[...launches].map(m=>+m[1]).sort((a,b)=>a-b)
  const [pos,prompt,n,halted,id]=step
  const expected=prompt||n>1?[]:Array.from({length:32},(_,i)=>i)
  assert.deepEqual(layers,expected,'dispatch mismatch at '+pos)
  if(halted)hits.push(pos)
  passes.push({pos,n,halted,calls:layers.length,same:plain.steps.find(s=>s[0]===pos)?.[4]===id})
  last=m.index+m[0].length
}
assert(hits.length>0 && hits.at(-1)===592 && request.output_tokens===512)
assert.deepEqual(hits,Array.from({length:593-hits[0]},(_,i)=>hits[0]+i))
const report={sha256:request.sha256,exact:request.sha256===plain.sha256,first: hits[0],
  positions:hits.length,dispatchesAfterStop:hits.length*32,drafted:request.timings.draft_n,
  accepted:request.timings.draft_n_accepted,sameAfterStop:passes.filter(s=>s.halted&&s.same).length}
console.log(report)
writeFileSync(results+'/integration.json',JSON.stringify({report,passes})+'\n')
