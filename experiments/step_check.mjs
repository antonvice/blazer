import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const [d,out,winner]=process.argv.slice(2)
const verified=[]
for(const task of ['explain','edit','extract','config']){
  for(const choice of new Set(['1111111','2222220',winner,'0002000'])){
    const root=d+'/'+task+'/'+choice
    const rows=readFileSync(root+'.jsonl','utf8').trim().split('\n').map(x=>JSON.parse(x))
    const log=readFileSync(root+'.log','utf8')
    const counts=Array(13).fill(0)
    for(const [,slot] of log.matchAll(/STEP_HIT (\d+)/g))counts[+slot]++
    const expected=Array(13).fill(0)
    // Cropping the final prompt layer to its last row triggers one extra
    // Q6_K down projection and (if enabled) one extra gate/up pair.
    for(const [i,v] of [...choice].entries())if(+v)
      expected[i*2+Number(v)-1]=16*[16,16,24,24,24,24,32][i]+(i===1||i===6?1:0)
    assert.equal(rows.length,17)
    assert.deepEqual(counts,expected)
    assert(!log.includes('LAB_AIR unavailable'))
    verified.push({task,choice,counts,rows})
  }
}
const checked=verified.flatMap(x=>x.rows)
console.log('Verified logits',checked.length,'peak',Math.max(...checked.map(x=>x.peak)),
  'max relative L2',Math.max(...checked.map(x=>x.relative_l2)))
writeFileSync(out+'/parity.json',JSON.stringify(verified)+'\n')
