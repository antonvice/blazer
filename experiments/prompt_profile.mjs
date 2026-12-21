// Keep the full synchronized stage groups separate from unsplit timings.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const [base,out]=process.argv.slice(2)
const path=f=>base+'/'+f
const read=f=>fs.readFileSync(path(f),'utf8').trim().split('\n').map(JSON.parse)
const save=(name,d)=>fs.writeFileSync(out+'/'+name+'.json',JSON.stringify(d,null,2)+'\n')
const median=a=>{
  assert(a.length && a.every(Number.isFinite))
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
const inputs=read('stock/inputs.json')[0]
assert.deepEqual(read('candidate/inputs.json')[0],inputs)
assert.deepEqual(inputs.map(x=>x.length),[48,112,512])
const stock=read('stock/profile.jsonl'),candidate=read('candidate/profile.jsonl')
function logits(arm,n,pass){
  const bytes=fs.readFileSync(path(arm+'/'+n+'-'+pass+'.bin'))
  assert.equal(bytes.length,248320*4)
  return new Float32Array(bytes.buffer,bytes.byteOffset,248320)
}
const groups={}
assert.equal(stock.length,12)
assert.equal(candidate.length,12)
for(const n of [48,112,512]){
  const rows=stock.filter(x=>x.n===n && x.trace)
  assert.equal(rows.length,2)
  const [a,b]=rows
  const pct={}
  for(const k of Object.keys(a.groups)){
    assert.equal(a.calls[k],b.calls[k])
    pct[k]=median(rows.map(r=>100*r.groups[k]/r.ms))
  }
  assert.deepEqual(a.calls,{attention:8,delta:24,'down residual':32,'gate up activation':32,
    'recurrent input':24,'recurrent output':24,vocabulary:1})
  const checks=[]
  for(let i=0;i<4;i++){
    const x=logits('stock',n,i),y=logits('candidate',n,i)
    let peak=0,err=0,norm=0,p=0,q=0
    for(let j=0;j<x.length;j++){
      const d=x[j]-y[j]
      if(x[j]>x[p])p=j
      if(y[j]>y[q])q=j
      peak=Math.max(peak,Math.abs(d))
      err+=d*d
      norm+=x[j]*x[j]
    }
    assert(p===q && norm>0 && err<1e-4*norm && peak<0.1)
    checks.push({pass:i,peak,relativeL2:Math.sqrt(err/norm),id:p})
  }
  groups[n]={pct,checks}
}
save('profile',{groups,stock,candidate,inputs})
const ops=read('ops.jsonl')
assert.equal(ops.length,20)
for(const r of ops){
  if(!r.times)continue
  assert.equal(r.times.length,12)
  r.summary={}
  for(const k of Object.keys(r.checks)){
    const ms=median(r.times.map(t=>t[k]))
    const pct=median(r.times.map(t=>100*(t[k]/t.stock-1)))
    r.summary[k]={ms,pct}
    assert(r.checks[k].rel<1e-4 && r.checks[k].peak<1e-3)
  }
}
save('ops',ops)
for(const [n,g] of Object.entries(groups))console.log(n,'FFN',(g.pct['gate up activation']+g.pct['down residual']).toFixed(1),'delta',g.pct.delta.toFixed(1))
for(const r of ops.filter(r=>r.times))console.log(r.n,r.op,Object.entries(r.summary).map(([name,s])=>name+' '+s.pct.toFixed(1)+'%').join(' '))
