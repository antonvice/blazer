import assert from 'node:assert/strict'
import {tune} from './select.mjs'

const tensor='blk.0.a.weight'
const scores=tensor+' q4_K 16 0.1 0.1\n'+tensor+' q5_K 20 0.099 0.099\n# complete 1\n'
for (const chip of ['Apple M4','Apple M5','simulated NVIDIA','simulated AMD']){
  const p={chip,tokens:1,runs:[]}
  for(const pass of [0,1,2,3]) for(const type of ['q4_K','q5_K'])
    p.runs.push({pass,type,names:[tensor],us:Array(11).fill(type==='q4_K'?8:10)})
  assert.match(tune(scores,20,p,chip).types[0],/q4_K$/)
  assert.throws(()=>tune(scores,20,p,'other'))
  assert.throws(()=>tune(scores,15,p,chip))
  assert.equal(tune(scores.replace('0.1 0.1','0.15 0.15'),20,p,chip).selected,0)
  p.runs[0].us.fill(12)
  assert.equal(tune(scores,20,p,chip).selected,0)
  p.runs.pop()
  assert.throws(()=>tune(scores,20,p,chip))
}
console.log('Hardware, budget, coverage, repeatability and quality gates passed')
