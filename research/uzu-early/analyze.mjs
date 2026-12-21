// Reconcile complete HTTP time against worker, GPU span and inter-buffer clocks.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {sum,median,interval} from '../../experiments/step_stats.mjs'
const file=f=>new URL(f,import.meta.url),read=f=>readFileSync(file(f),'utf8')
const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
const med=(a,f)=>median(a.map(f))
const changes=(a,f)=>{
  const diffs=a.map(p=>({saved:f(p)}))
  return {n:a.length,wins:diffs.filter(r=>r.saved>0).length,median:med(diffs,t=>t.saved),ci:interval(diffs)}
}
const s=JSON.parse(read('stats.json'))
assert.equal(s.primary.n,30)
assert.equal(read('parity.jsonl'),read('../uzu-pulse/parity.jsonl'))
assert.equal(read('cache-tests.jsonl'),read('../uzu-pulse/cache-tests.jsonl'))
assert.equal(read('limits.json'),read('../uzu-pulse/limits.json'))
assert.deepEqual(rows('edges').map(t=>t.schedule),['default','0','1','2'])
const report={}
const submission=r=>{
  const {steps,after,gap_ms,fast_projections}=r.submission
  assert.equal(steps,r.n-Number(r.cap===r.n))
  assert.equal(after,1)
  assert.equal(fast_projections,false)
  assert(Number.isFinite(gap_ms)&&gap_ms<=r.gpu)
}
const triples=Object.values(Object.groupBy(rows('chats'),t=>t.index)).map(g=>Object.fromEntries(g.map(t=>[t.arm,t])))
assert.equal(triples.length,30)
for(const r of rows('one').filter(t=>t.arm==='lab'))submission(r)
for(const {lab,prior} of triples){
  submission(lab)
  assert.equal(lab.n,prior.n)
  assert.equal(prior.submission,undefined)
  for(const t of [lab,prior]){
    assert(t.worker>t.gpu&&t.ms>t.worker)
    t.buffers=t.gpu-(t.submission?.gap_ms??0)
    t.outside=t.worker-t.buffers
    t.adapter=t.ms-t.worker
  }
}
const prev=s.priorVsUzu
report.previousConsistent10=prev.ten>=16&&prev.ci95[0]>10&&prev.block95[0]>10&&
  Object.values(s.control.caps).every(c=>c.paired>=10)
report.actualSplits=sum(triples,t=>t.lab.submission.steps)
report.gapUs=med(triples.filter(t=>t.lab.submission.steps),t=>1000*t.lab.submission.gap_ms/t.lab.submission.steps)
report.pairs=triples.map(({lab,prior,uzu})=>({
  index:lab.index,cap:lab.cap,block:lab.block,n:lab.n,
  prior:100*(1-prior.ms/uzu.ms),lab:100*(1-lab.ms/uzu.ms),
  change:100*(1-lab.ms/prior.ms),ms:(prior.ms-lab.ms)/lab.n,
  outside:(prior.outside-lab.outside)/lab.n,
  buffers:(prior.buffers-lab.buffers)/lab.n
}))
// Optimistic accounting exercise. Hold the old GPU durations and HTTP adapter fixed.
const frontier=triples.map(({prior,uzu,lab})=>{
  const floor=prior.ms-prior.outside
  return {index:lab.index,ceiling:100*(1-floor/uzu.ms),
    share:100*prior.outside/prior.ms,stillNeeded:Math.max(0,(floor-0.9*uzu.ms)/prior.n)}
})
const misses=frontier.filter(t=>t.stillNeeded>0)
report.optimistic={frontier,outsideShare:med(frontier,t=>t.share),paired:med(frontier,t=>t.ceiling),
  ten:30-misses.length,msPerTokenOnMiss:misses.length?med(misses,t=>t.stillNeeded):0}
report.cost={}
for(const k of ['outside','buffers','worker','adapter','ms']){
  const per=arm=>med(triples,t=>t[arm][k]/t[arm].n)
  const delta=sum(triples,t=>t.prior[k]-t.lab[k])
  report.cost[k]={prior:per('prior'),early:per('lab'),totalMs:delta,
    ...changes(triples,t=>(t.prior[k]-t.lab[k])/t.lab.n)}
}
const c=report.cost
assert(Math.abs(c.buffers.totalMs+c.outside.totalMs+c.adapter.totalMs-c.ms.totalMs)<1e-5)
report.orders={}
for(const [position,g] of Object.entries(s.byOrder))report.orders[position]={n:g.n,prior:g.vs_prior.ms,uzu:g.vs_uzu.ms}
report.holdoutBlocks=Object.values(s.byBlock).map(b=>({prior:b.vs_prior.ms.paired,uzu:b.vs_uzu.ms.paired}))
const trials=rows('schedule')
assert.equal(trials.length,108)
const launches=Object.values(Object.groupBy(trials,t=>t.block+'-'+t.after))
assert.equal(launches.length,18)
for(const [i,g] of launches.entries()){
  assert.equal(g.length,6)
  assert(g.every(t=>t.begin===g[0].begin&&t.end===g[0].end))
  if(i)assert(launches[i-1][0].end<=g[0].begin)
}
const orders=Object.values(Object.groupBy(launches,g=>g[0].block)).map(g=>g.map(x=>x[0].after).join(''))
assert.equal(new Set(orders).size,6)
const tasks=Object.values(Object.groupBy(trials,t=>t.block+'-'+t.key)).map(g=>g.toSorted((x,y)=>x.after-y.after))
assert.equal(tasks.length,36)
for(const g of tasks){
  assert.deepEqual(g.map(t=>t.after),[0,1,2])
  assert.equal(new Set(g.map(t=>t.hash)).size,1)
  for(const t of g)t.other=(t.ms-t.gpu+t.gap)/t.n
}
report.development=[0,1,2].map(k=>{
  const paired=(a,f)=>med(a,t=>100*(1-f(t[k])/f(t[0])))
  return {after:k,ms:med(tasks,t=>t[k].ms),outside:med(tasks,t=>t[k].other),
    saved:paired(tasks,r=>r.ms),wins:tasks.filter(t=>t[k].ms<t[0].ms).length,
    decode:paired(tasks,r=>r.ms-r.first),
    blocks:Object.values(Object.groupBy(tasks,t=>t[0].block)).map(g=>paired(g,t=>t.ms))}
})
const raw=JSON.stringify(report,(_,v)=>typeof v==='number'?Math.round(v*100000)/100000:v,2)+'\n'
writeFileSync(file('analysis.json'),raw)
const {pairs,optimistic:{frontier:_,...model},...summary}=JSON.parse(raw)
console.log({...summary,model})
