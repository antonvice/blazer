import {readFileSync,writeFileSync} from 'node:fs'
import {median} from '../../experiments/step_stats.mjs'
import assert from 'node:assert/strict'
const name=process.argv[2]||'sweep'
const rows=readFileSync(new URL(name+'.jsonl',import.meta.url),'utf8').trim().split('\n').map(JSON.parse)
let results={}
for(const [op,items] of Object.entries(Object.groupBy(rows,t=>t.op))){
  const groups=Object.groupBy(items,t=>t.variant)
  const base=groups.base
  const stats={ms:median(base.map(t=>t.ms)),rows:base[0].rows}
  for(const [v,g] of Object.entries(groups)){
    assert.deepEqual(g.map(t=>t.pass),base.map(t=>t.pass))
    const diffs=g.map((t,i)=>100*(1-t.ms/base[i].ms))
    stats[v]={saved:median(diffs),wins:diffs.filter(t=>t>0).length,n:g.length}
  }
  results[op]=stats
}
console.table(Object.fromEntries(Object.entries(results).map(([op,g])=>[op,Object.fromEntries(Object.entries(g).map(([k,v])=>[k, typeof v=='object'?v.saved.toFixed(1):v]))])))
writeFileSync(new URL(name+'-stats.json',import.meta.url),JSON.stringify(results,null,2)+'\n')
