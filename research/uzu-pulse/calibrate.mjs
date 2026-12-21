import {readFileSync,writeFileSync} from 'node:fs'
import {median} from '../../experiments/step_stats.mjs'
import assert from 'node:assert/strict'
const name=process.argv[2]||'screen',folder=new URL('.',import.meta.url)
const rows=readFileSync(new URL(name+'.jsonl',folder),'utf8').trim().split('\n').map(JSON.parse)
const report={}
const groups=Object.groupBy(rows,r=>r.arm)
for(const [arm,g] of Object.entries(groups)){
  const pairs=g.flatMap(r=>{
    const b=groups.m0.find(t=>t.key===r.key&&r.pass===t.pass)
    if(!b&&process.argv.includes('partial'))return []
    assert(b&&r.hash===b.hash)
    return [[b,r]]
  })
  if(!process.argv.includes('partial'))assert.equal(g.length,groups.m0.length)
  const stats=f=>{
    const diffs=pairs.map(([b,r])=>100*(1-f(r)/f(b)))
    return {saved:median(diffs),wins:diffs.filter(v=>v>0).length}
  }
  report[arm]={n:pairs.length,request:stats(t=>t.ms),decode:stats(t=>t.ms-t.ttft),gpu:stats(t=>t.gpu),outside:median(g.map(t=>(t.ms-t.gpu)/t.tokens.length))}
  const {n,request,decode,gpu,outside}=report[arm]
  console.log(arm,n,request.wins,...[request.saved,decode.saved,gpu.saved,outside].map(x=>x?.toFixed(2)))
}
if(!process.argv.includes('partial'))writeFileSync(new URL(name+'-stats.json',folder),JSON.stringify(report,null,2)+'\n')
