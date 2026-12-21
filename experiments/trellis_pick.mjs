import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median} from './step_stats.mjs'
const dir=process.argv[2]
const runs=readFileSync(dir+'/screen.jsonl','utf8').trim().split('\n').map(JSON.parse)
assert.equal(runs.length,15)
for(let j=0;j<3;j++){
  const samples=runs.filter(r=>r.j===j)
  assert.deepEqual(samples.map(r=>r.rows).sort(),[0,1,2,3,4])
  for(const r of samples)assert.deepEqual(r.tokens,samples[0].tokens)
}
const gpu=[1,2,3,4].map(rows=>{
  const samples=runs.filter(r=>r.rows===rows)
  return {rows,rate:median(samples.map(r=>r.tps)),ms:median(samples.map(r=>r.ms))}
}).sort((a,b)=>b.rate-a.rate)
const rows=gpu[0].rows
console.log({rows,gpu})
writeFileSync(dir+'/choice.json',JSON.stringify({rows,gpu},null,2)+'\n')
