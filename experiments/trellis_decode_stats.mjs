// Paired calibration diagnostics only. Scoring stays in trellis_isolated_stats.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,sum} from './step_stats.mjs'
const root=process.argv[2]||'research/uzu-decode'
const read=f=>readFileSync(root+'/'+f+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
const cmp=(pairs,f)=>{
  const saved=pairs.map(([a,b])=>100*(1-f(a)/f(b)))
  return {paired:median(saved),wins:saved.filter(t=>t>0).length,n:saved.length}
}
const metric=pairs=>{
  for(const [a,b] of pairs){
    assert.equal(a.prompt_tokens,b.prompt_tokens)
    assert.deepEqual(a.tokens,b.tokens)
  }
  return {full:cmp(pairs,t=>t.ms),first:cmp(pairs,t=>t.ttft_ms),decode:cmp(pairs,t=>(t.ms-t.ttft_ms)/(t.tokens.length-1))}
}
const data={sweeps:{},screens:{}}
for(const name of ['bracket','layout','rows']){
  const rows=read(name),old=rows.filter(t=>t.variant==='old')
  const trials=Object.groupBy(rows,r=>r.variant)
  const n=name==='bracket'?28:20
  const results={}
  for(const [k,r] of Object.entries(trials)){
    const ops=Object.groupBy(r,t=>t.op)
    assert.equal(Object.keys(ops).length,16)
    results[k]={}
    for(const [op,v] of Object.entries(ops)){
      const controls=old.filter(t=>t.op===op)
      assert.equal(v.length,n)
      const pairs=v.map((t,i)=>{
        assert(t.pass===i&&controls[i].pass===i&&t.rows===controls[i].rows&&t.ms>0)
        return [t,controls[i]]
      })
      results[k][op]={ms:median(v.map(t=>t.ms)),...cmp(pairs,t=>t.ms)}
    }
  }
  data.sweeps[name]=results
}
const modes=read('reuse')
for(const [k,rows] of Object.entries(Object.groupBy(modes,t=>t.plan))){
  assert.equal(rows.length,12)
  data.screens[k]=metric(rows.map(r=>[r,modes.find(t=>t.plan===0&&t.round===r.round&&t.i===r.i)]))
}
for(const dir of ['aligned/','']){
  const both=read(dir+'calibration')
  assert.equal(both.length,24)
  const lab=both.filter(r=>r.arm==='lab')
  const pairs=lab.map(r=>[r,both.find(t=>t.arm==='prior'&&t.task===r.task&&Math.abs(t.pass-r.pass)===1)])
  data[dir?'aligned':'compact']=metric(pairs)
}
data.dotRows=sum(read('rows').filter(r=>r.variant==='old'&&!r.pass),r=>r.rows)
writeFileSync(root+'/kernels.json',JSON.stringify(data,null,2)+'\n')
console.log(data.screens,data.aligned,data.compact)
