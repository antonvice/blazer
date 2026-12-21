import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {median,sum} from '../../experiments/step_stats.mjs'
const file=f=>new URL(f,import.meta.url)
const data=f=>readFileSync(file(f),'utf8')
const rows=f=>data(f).split('\n').filter(l=>l.startsWith('{')).map(JSON.parse)
const med=(a,f)=>median(a.map(f))
const report={}
for(const f of ['screen','combine']){
  const g=rows(f+'.jsonl')
  assert.equal(g.length,f==='screen'?120:60)
  for(const k of Object.values(Object.groupBy(g,t=>t.key+'-'+t.pass)))assert.equal(new Set(k.map(r=>r.hash)).size,1)
}
assert.equal(rows('cache-tests.jsonl').filter(r=>r.matched===57).length,29)
assert.equal(JSON.parse(data('limits.json')).prompt,1022)
assert.equal(data('parity.jsonl'),data('../uzu-lanes/parity.jsonl'))
const calls=rows('chats.jsonl')
const answers=Object.values(Object.groupBy(calls,t=>t.index)).map(g=>Object.fromEntries(g.map(r=>[r.arm,r])))
assert.equal(answers.length,30)
report.pairs=answers.map(({prior,lab,uzu})=>({
  index:lab.index,cap:lab.cap,n:lab.n,block:lab.block,
  prior:100*(1-prior.ms/uzu.ms),lab:100*(1-lab.ms/uzu.ms)
}))
const hashes=arm=>rows(arm+'.jsonl').map(r=>r.hash)
assert.equal(hashes('lab').length,6)
assert.deepEqual(hashes('prior'),hashes('lab'))
for(const arm of ['prior','lab']){
  const timed=calls.filter(r=>r.arm===arm)
  const log=rows(arm+'.log'),steps=log.filter(r=>r.ms).slice(8).filter(r=>r.pos)
  const times=log.filter(r=>r.gpu_start).slice(8).filter(r=>r.tokens===1)
  assert.equal(times.length,steps.length)
  const count=sum(rows(arm+'.jsonl'),t=>t.tokens.length-1)
  assert.equal(count,steps.length)
  const stages={}
  for(const k of ['up','down','in','out','head','rotateQ'])stages[k]=med(steps,r=>r.ms[k])
  report[arm]={
    dispatches:[...new Set(steps.map(t=>t.dispatches))],steps:steps.length,stages,
    gap:med(times,r=>r.split_gap_ms??0),
    gpu:med(timed,t=>t.gpu/t.n),outside:med(timed,t=>(t.worker-t.gpu)/t.n),
    nativeRate:med(timed,t=>1000*(t.n-1)/(t.worker-t.ttft)),
    aggregateRate:1000*sum(timed,t=>t.n-1)/sum(timed,t=>t.worker-t.ttft),
    footprint:med(timed,t=>t.footprint)
  }
}
const outside=r=>(r.worker-r.gpu)/r.n
report.delta={
  outsideWins:answers.filter(t=>outside(t.lab)<outside(t.prior)).length,
  outsideMs:med(answers,t=>outside(t.prior)-outside(t.lab)),
  gpuWins:answers.filter(t=>t.lab.gpu<t.prior.gpu).length,
  gpuMs:med(answers,t=>(t.prior.gpu-t.lab.gpu)/t.lab.n),
  msNeeded:med(answers,t=>(t.lab.ms-.9*t.uzu.ms)/(t.lab.n-1))
}
// Separate diagnostic. Match identical generated positions across dispatch offsets.
function measureCuts(name){
  const trace=rows(name+'.log').slice(8)
  const cutCalls=rows(name+'.jsonl')
  const splits={}
  let offset=0
  assert.equal(cutCalls.length,30)
  assert.deepEqual(cutCalls.map(t=>t.hash),hashes('cut'))
  for(const r of cutCalls){
    const p=trace[offset++]
    assert.equal(p.cut,-1)
    assert.equal(p.tokens,r.n)
    for(let i=1;i<r.tokens.length;i++){
      const t=trace[offset++]
      assert.equal(t.position,r.n+i-1)
      assert.equal(t.tokens,1)
      const span=1000*(t.gpu_end-t.gpu_start),gap=t.split_gap_ms
      const key=r.key+'-'+i
      const pos=(splits[key]??={})
      assert(!pos[t.cut]&&span>0&&t.wall>0)
      pos[t.cut]={ms:t.wall,span,gap,outside:t.wall-span,rest:t.wall-span+gap,active:span-gap}
    }
  }
  assert.equal(offset,trace.length)
  for(const calls of Object.values(Object.groupBy(cutCalls,r=>r.key))){
    assert.equal(calls.length,5)
    assert.equal(new Set(calls.map(r=>r.hash)).size,1)
  }
  const stats={}
  const matched=Object.values(splits)
  for(const k of [0,1,2,4,8]){
    const times=Object.fromEntries(['ms','span','gap','outside','rest','active'].map(v=>[v,med(matched,t=>t[k][v])]))
    stats[k]={...times,n:matched.length,wins:matched.filter(t=>t[k].ms<t[0].ms).length,
      paired:med(matched,t=>100*(1-t[k].ms/t[0].ms)),pairedMs:med(matched,t=>t[0].ms-t[k].ms),
      overheadSaved:med(matched,t=>t[0].rest-t[k].rest)}
  }
  return stats
}
report.cuts=measureCuts('cut')
report.reverse=measureCuts('reverse')
const clean=JSON.stringify(report,(_,v)=>typeof v==='number'?Math.round(v*10000)/10000:v,2)+'\n'
writeFileSync(file('analysis.json'),clean)
console.log(report.prior,report.lab,report.delta)
