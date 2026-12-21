// A traced diagnostic, excluded from all latency claims.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const [d,out]=process.argv.slice(2)
const json=f=>JSON.parse(fs.readFileSync(f))
const {winner}=json(out+'/choice.json'),ref=json('research/solo/profile.json').plain
const r=json(d+'/mojo-halt.jsonl')
const log=fs.readFileSync(d+'/mojo-halt.log','utf8').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).at(-1)
assert.equal(r.output_tokens,512)
assert(!log.includes('LAB_AIR unavailable'))
const expected=Array(12).fill(0),tail=[]
for(const [i,v] of [...winner].entries())if(+v)expected[i===6?11:2*i+Number(v)-1]=[24,32,24,24,32,24,32][i]
const stages=log.split('SOLO_STEP ')
for(let i=1;i<stages.length;i++){
  const [pos,prompt,n,halted,token]=JSON.parse(stages[i].split('\n')[0])
  if(!halted)continue
  assert(!prompt&&n===1)
  const counts=Array(12).fill(0)
  for(const [,s] of stages[i-1].matchAll(/STEP_HIT (\d+)/g))counts[+s]++
  assert.deepEqual(counts,expected)
  tail.push({pos,same:token===ref.steps.find(s=>s[0]===pos)[4]})
}
if(tail.length)assert.equal(tail.at(-1).pos,592)
const result={winner,sha256:r.sha256,exact:r.sha256===ref.sha256,perStep:expected,
  drafted:r.timings.draft_n,accepted:r.timings.draft_n_accepted,steps:tail.length,
  firstDifference:tail.find(t=>!t.same)?.pos??null}
console.log(result)
fs.writeFileSync(out+'/halt.json',JSON.stringify({...result,tail})+'\n')
