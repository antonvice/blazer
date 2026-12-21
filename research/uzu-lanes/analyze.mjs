// Within-input comparisons. Profile timings have separate encoders and are diagnostic.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {median} from '../../experiments/step_stats.mjs'
import assert from 'node:assert/strict'
const root=new URL('.',import.meta.url)
const lines=f=>readFileSync(new URL(f,root),'utf8').split('\n').filter(l=>l.startsWith('{')).map(JSON.parse)
const med=(items,f)=>median(items.map(f))
const report={}
function compare(pairs,f){
  const pct=pairs.map(([x,y])=>100*(1-f(y)/f(x)))
  return {n:pairs.length,wins:pct.filter(x=>x>0).length,saved:median(pct),
    prior:med(pairs,([x])=>f(x)),candidate:med(pairs,([,y])=>f(y))}
}
for(const [name,n,profile] of [['initial',80],['profile',48,true],['wide',96,true],['vector',64,true],['confirm',72],['choice',48]]){
  const data=lines(name+'.jsonl')
  assert.equal(data.length,n)
  if(profile){
    const counters=lines(name+'.log').slice(2)
    assert.equal(counters.length,n)
    for(const [i,r] of data.entries()){
      const {count,ms}=counters[i]
      assert.equal(count,r.n)
      r.rec=ms.delta??ms.coefficients+ms.recurrentGate+(ms.scan??ms.recurrentRows)
      assert(r.rec>0)
      r.matrix=ms.up+ms.down+ms.in+ms.out
    }
  }
  const groups=Object.values(Object.groupBy(data,r=>r.key+'-'+r.pass))
  const stats={}
  for(const arm of new Set(data.map(r=>r.arm))){
    const pairs=groups.map(g=>{
      const prior=g.find(x=>x.arm==='base'),lab=g.find(x=>x.arm===arm)
      assert.equal(lab.hash,prior.hash)
      return [prior,lab]
    })
    if(profile){
      stats[arm]={scan:compare(pairs,r=>r.rec),byLength:Object.values(Object.groupBy(pairs,([r])=>r.n)).map(g=>({
        n:g[0][0].n,ms:med(g,([,r])=>r.rec),projection:med(g,([,r])=>r.matrix)}))}
    }else if(arm!=='base')stats[arm]={ttft:compare(pairs,r=>r.ttft),request:compare(pairs,r=>r.ms)}
  }
  report[name]=stats
}
if(existsSync(new URL('threads.jsonl',root))){
  const threads=lines('threads.jsonl')
  assert.equal(threads.length,96)
  const pairs=Object.values(Object.groupBy(threads,r=>r.key+'/'+r.i+'/'+r.pass)).map(g=>{
    assert.equal(g.length,2)
    const old=g.find(r=>r.arm==='prior'),lab=g.find(r=>r.arm==='lab')
    for(const key of ['n','ids','tokens','state'])assert.deepEqual(old[key],lab[key])
    assert(lab.cached>=old.cached)
    return [old,lab]
  })
  function summarize(data){
    const turns=data.filter(([r])=>r.i>0),recovered=turns.filter(([a,b])=>a.cached<b.cached)
    const sum=(p,i,k)=>p.reduce((s,t)=>s+t[i][k],0)
    const stats=p=>({n:p.length,before:p.filter(([x])=>x.cached).length,after:p.filter(([,x])=>x.cached).length,
      tokens:sum(p,0,'n'),cached:[sum(p,0,'cached'),sum(p,1,'cached')],ttft:compare(p,r=>r.ttft),
      ttftTotal:[sum(p,0,'ttft'),sum(p,1,'ttft')]})
    return {all:stats(data),turns:stats(turns),recovered:stats(recovered)}
  }
  report.history=summarize(pairs)
  const cases=lines('cache-tests.jsonl')
  assert.equal(cases.length,29)
  assert(cases.every(r=>r.matched===57))
  assert.deepEqual(lines('dual-session.jsonl'),cases)
  if(existsSync(new URL('cache-only.jsonl',root))){
    const control=lines('cache-only.jsonl')
    assert.equal(control.length,threads.length)
    const cache=pairs.map(pair=>pair.map(r=>{
      const row=control.find(t=>t.arm===r.arm&&t.key===r.key&&t.i===r.i&&t.pass===r.pass)
      for(const key of ['n','ids','tokens','state','cached'])assert.deepEqual(row[key],r[key])
      return row
    }))
    report.cacheOnly=summarize(cache)
  }
}
if(existsSync(new URL('stages.jsonl',root))){
  const counters=lines('stages.log').slice(2),normal=lines('untimed-stages.jsonl')
  const calls=lines('stages.jsonl')
  assert.equal(calls.length,8)
  assert.equal(normal.length,calls.length)
  assert.deepEqual(lines('installed-screen.jsonl').map(r=>r.hash),normal.map(r=>r.hash))
  let i=0
  for(const [j,r] of calls.entries()){
    assert.equal(r.hash,normal[j].hash)
    const p=counters[i++]
    assert(p.pos===0&&p.count===r.n&&p.ms.scan>0)
    for(let k=1;k<r.tokens.length;k++){
      const d=counters[i++]
      assert(d.pos===r.n+k-1&&d.count===1)
    }
  }
  assert.equal(i,counters.length)
  function shares(a){
    const values=a.map(({ms:m})=>[m.up,m.down,m.in,m.out,m.head,m.delta??m.scan+m.coefficients+m.recurrentGate,
      Object.values(m).reduce((v,w)=>v+w,0)])
    const sums=values.reduce((v,w)=>v.map((x,i)=>x+w[i]))
    const total=sums.pop()
    return {steps:a.length,pct:[...sums,total-sums.reduce((x,y)=>x+y)].map(x=>100*x/total)}
  }
  report.stages={prompt:shares(counters.filter(r=>!r.pos)),decode:shares(counters.filter(r=>r.pos))}
  const warp=lines('reduction.log'),refs=lines('parity.jsonl').filter(r=>r.step===0)
  assert.deepEqual(warp.map(r=>r.task),refs.map(r=>r.task))
  assert(warp.every((r,i)=>r.step===0&&r.argmax===refs[i].argmax))
  report.warp={prompts:warp.length,firstLayerMismatch:warp.filter(r=>r.state.bad&&r.state.first===0).length,
    changed:warp.filter(r=>r.predicted!==r.argmax).map(r=>[r.task,r.argmax,r.predicted])}
}
const raw=JSON.stringify(report,(_,x)=>typeof x==='number'?Math.round(x*1000)/1000:x,2)+'\n'
writeFileSync(new URL('screen-stats.json',root),raw)
console.log(report.vector.four.scan,report.choice.four,report.history??'history pending')
