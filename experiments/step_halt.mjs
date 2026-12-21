import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const [d,out]=process.argv.slice(2)
const ref=JSON.parse(readFileSync('results/solo/profile.json')).plain
const trial=JSON.parse(readFileSync(d+'/mojo-halt.jsonl'))
const log=readFileSync(d+'/mojo-halt.log','utf8').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).at(-1)
const winner=JSON.parse(readFileSync(out+'/confirmation.json')).winner
assert(!log.includes('LAB_AIR unavailable'))
const stages=log.split('SOLO_STEP ')
const tail=[]
for(let i=1;i<stages.length;i++){
  const [pos,prompt,n,halted,token]=JSON.parse(stages[i].split('\n')[0])
  const launches=Array(13).fill(0)
  for(const [,s] of stages[i-1].matchAll(/STEP_HIT (\d+)/g))launches[+s]++
  if(halted){
    assert(!prompt && n===1)
    const expected=Array(13).fill(0)
    for(const [op,value] of [...winner].entries())
      if(+value)expected[2*op+Number(value)-1]=[16,16,24,24,24,24,32][op]
    assert.deepEqual(launches,expected)
    tail.push({pos,launches,same:token===ref.steps.find(s=>s[0]===pos)[4]})
  }
}
assert.equal(trial.output_tokens,512)
if(tail.length)assert.equal(tail.at(-1).pos,592)
else assert(!/LAB_PRICE \[[^\]]+,1\]/.test(log),'shutdown without ordinary steps')
const report={winner,sha256:trial.sha256,exact:trial.sha256===ref.sha256,first:tail[0]?.pos??null,
  count:tail.length,matched:tail.filter(t=>t.same).length,accepted:trial.timings.draft_n_accepted,
  drafted:trial.timings.draft_n}
console.log(report)
writeFileSync(out+'/halt.json',JSON.stringify({report,tail})+'\n')
