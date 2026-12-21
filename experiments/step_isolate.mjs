import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const [d,out]=process.argv.slice(2)
const median=a=>{
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
const pairs=[]
const group='input + conv'
for(const task of ['explain','edit','extract','config']){
  const rows=readFileSync(d+'/'+task+'/isolate.jsonl','utf8').trim().split('\n').map(r=>JSON.parse(r))
  for(let i=3;i<=26;i++){
    const p=rows.filter(r=>r.i===i)
    assert.equal(p.length,2)
    const [control,mojo]=p.sort((a,b)=>Number(a.choice)-Number(b.choice))
    assert.equal(control.choice,'0000000')
    assert.equal(mojo.choice,'0002000')
    assert.equal(control.token,mojo.token)
    for(const r of p)assert(r.calls[group]===24 && r.bytes[group]===346030080)
    const a=control.groups[group],b=mojo.groups[group]
    pairs.push({task,i,stockFirst:control.order===0,control:a,mojo:b,saved:100*(1-b/a)})
  }
}
function summarize(rows){
  return {pairs:rows.length,ms:[median(rows.map(r=>r.control)),median(rows.map(r=>r.mojo))],
    saved:median(rows.map(r=>r.saved)),wins:rows.filter(r=>r.saved>0).length}
}
const overall=summarize(pairs)
const byOrder=[true,false].map(v=>summarize(pairs.filter(r=>r.stockFirst===v)))
const byTask=Object.fromEntries([...new Set(pairs.map(r=>r.task))].map(t=>[t,summarize(pairs.filter(r=>r.task===t))]))
console.log(overall,byOrder,byTask)
writeFileSync(out+'/isolate.json',JSON.stringify({overall,byOrder,byTask,pairs},null,2)+'\n')
