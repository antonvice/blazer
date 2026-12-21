// Compare each candidate against its same-rotation stock call. Pick by the
// median ratio across the three timed shapes, weighting each shape equally.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const [base,out]=process.argv.slice(2)
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim().split('\n').map(JSON.parse)
const ops=read('ops.jsonl')
const shared=process.argv[4]==='shared'
const blocked=shared && !!ops[0].checks.block8
const modes=shared?['stock','wide16','shared',...(blocked?['block8','block8x2']:['padded','ping'])]:
  ['stock','16','32','wide16','wide32']
const median=a=>a.toSorted((a,b)=>a-b)[a.length>>1]
assert.deepEqual(ops.map(r=>r.n),[31,32,33,48,65,112,512,513])
for(const row of ops){
  for(const k of modes){
    assert.equal(row.checks[k].peak,0)
    assert.equal(row.checks[k].rel,0)
  }
  if(![48,112,512].includes(row.n))continue
  assert.equal(row.times.length,15)
  row.summary={}
  for(const k of modes){
    assert(row.times.every(t=>t[k]>0))
    row.summary[k]={ms:median(row.times.map(t=>t[k])),
      ratio:median(row.times.map(t=>t[k]/t.stock)),wins:row.times.filter(t=>t[k]<t.stock).length}
    if(shared)row.summary[k].vsRegister={
      ratio:median(row.times.map(t=>t[k]/t.wide16)),wins:row.times.filter(t=>t[k]<t.wide16).length}
  }
}
const score=k=>median(ops.filter(o=>o.summary).map(o=>o.summary[k].ratio))
const tile=modes.slice(blocked?3:shared?2:1).sort((a,b)=>score(a)-score(b))[0]
const result={tile,ops}
if(fs.existsSync(base+'/candidate/profile.jsonl')){
  const ref=read('stock/profile.jsonl')
  const test=read('candidate/profile.jsonl')
  const inputs=read('stock/inputs.json')
  assert.deepEqual(read('candidate/inputs.json'),inputs)
  assert.equal(test.length,12)
  assert.equal(ref.length,test.length)
  result.logits=test.map((row,i)=>{
    const {n,pass,id}=row
    assert.deepEqual([n,pass,id],[ref[i].n,ref[i].pass,ref[i].id])
    const load=dir=>fs.readFileSync(base+'/'+dir+'/'+n+'-'+pass+'.bin')
    const raw=load('stock')
    assert.equal(raw.length,248320*4)
    assert(raw.equals(load('candidate')),'final logit bytes differ at '+n+' pass '+pass)
    return {n,pass,id,exact:true}
  })
  const log=fs.readFileSync(base+'/candidate/profile.log','utf8')
  const hits=[...log.matchAll(/LAB_FUSED (\w+) (\d+) (\S+)/g)]
  assert(hits.length && hits.every(m=>m[1]===tile))
  result.calls=Object.fromEntries([48,112,512].map(n=>{
    const layers=hits.filter(m=>+m[2]===n)
    assert(new Set(layers.map(m=>m[3])).size>=62)
    return [n,layers.length]
  }))
  result.inputs=inputs
}
fs.writeFileSync(out+'/kernel.json',JSON.stringify(result,null,2)+'\n')
console.log(tile)
