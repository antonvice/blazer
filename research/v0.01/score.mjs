import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,interval} from '../../experiments/step_stats.mjs'
const read=f=>readFileSync(new URL(f,import.meta.url),'utf8')
const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
const save=(f,v)=>writeFileSync(new URL(f,import.meta.url),v)
const arms=['ours','uzu','mlx2','mlx4','q2','q4']
const {list}=JSON.parse(read('../uzu-early/sources.json'))
const prior=rows('../uzu-early/chats').filter(t=>t.arm==='prior')
const launches=rows('sessions'),sessions=launches.filter(t=>t.ok)
for(const [i,t] of launches.entries()){
  if(i)assert(launches[i-1].end<=t.begin)
  if(!t.ok)assert(t.exit===0&&t.ready>0&&!t.warm&&t.end>t.begin)
}
const all=rows('measure'),tests=JSON.parse(read('checks.json'))
const full=all.filter(r=>r.kind==='full'),probes=all.filter(r=>r.kind==='probe')
const checks=all.filter(r=>r.kind==='check')
const same=(a,b)=>assert.deepEqual(a,b)
const med=(g,f)=>median(g.map(f)),count=(g,f)=>g.filter(f).length
const find=(a,arm,i)=>a.find(t=>t.arm===arm&&t.index===i)
same([sessions.length,full.length,probes.length,checks.length,all.length],[36,180,180,72,432])
const positions=new Set(),before=new Set()
for(const [i,s] of sessions.entries()){
  const {block,arm}=s
  assert(s.ok&&s.pid&&s.end>s.begin&&(s.exit===0||s.signal==='SIGTERM'))
  if(i)assert(sessions[i-1].end<=s.begin)
  same(block,Math.floor(i/6))
  positions.add([i%6,arm].join())
  if(i%6)before.add([sessions[i-1].arm,arm].join())
  const g=all.slice(i*12,i*12+12)
  assert(g.every(t=>t.block===block&&t.arm===arm&&t.ms>0&&t.ttft>=0&&t.n>=0&&t.n<=t.cap))
  same(g.slice(0,5).map(t=>t.index),list.slice(block*5,block*5+5).map(t=>t.index))
  same(g.slice(-2).map(t=>t.index),[block*2,block*2+1])
}
same([positions.size,before.size],[36,30])
const paired=[]
for(const {index} of list){
  const ref=prior.find(t=>t.index===index)
  for(const arm of arms){
    const f=find(full,arm,index),p=find(probes,arm,index)
    same([f.input,p.input,f.cap,p.cap],[ref.input,ref.input,128,1])
    if(arm!=='uzu')same(f.ids,ref.ids)
    assert(f.footprint>0&&f.ms>f.ttft&&f.sha.length===64)
    f.probe=p.ms
    f.tps=f.n>1?1000*(f.n-1)/(f.ms-f.ttft):null
    f.complete=f.n===128&&!f.stop
  }
  const a=find(full,'ours',index),b=find(full,'uzu',index)
  paired.push({index,block:a.block,saved:100*(1-a.ms/b.ms),ms:a.ms,stock:b.ms,
    sameText:a.sha===b.sha,trim:a.trim===b.trim,matched:a.complete&&b.complete,
    memory:100*(1-a.footprint/b.footprint),rate:100*(a.tps/b.tps-1),
    first:100*(1-a.ttft/b.ttft),probe:100*(1-a.probe/b.probe)})
}
for(const c of checks)c.pass=c.text.trim()===tests[c.index][1]
const metrics={}
for(const arm of arms){
  const g=full.filter(r=>r.arm===arm),complete=g.filter(t=>t.complete)
  const tps=g.filter(t=>t.tps!==null)
  const qs=checks.filter(t=>t.arm===arm)
  same(qs.map(t=>t.index),tests.map((_,i)=>i))
  const p90=k=>g.map(t=>t[k]).sort((a,b)=>a-b)[26]
  metrics[arm]={ms:med(g,t=>t.ms),ttft:med(g,t=>t.ttft),probe:med(g,t=>t.probe),
    tokens:g.reduce((n,r)=>n+r.n,0),tps:med(tps,t=>t.tps),rates:tps.length,
    full:complete.length,fullMs:med(complete,t=>t.ms),fullTps:med(complete,t=>t.tps),
    empty:count(g,t=>!t.chars),p90:p90('ms'),p90ttft:p90('ttft'),
    gb:med(g,t=>t.footprint/1e9),rss:med(g,t=>t.rss/1e9),checks:count(qs,t=>t.pass),
    warm:med(sessions.filter(s=>s.arm===arm),s=>s.ready+s.warm)}
}
function bootstrap(blocks){
  let seed=6252
  const a=Array.from({length:10000},()=>median(blocks.flatMap(()=>{
    seed=(Math.imul(1664525,seed)+1013904223)>>>0
    return blocks[Math.floor(seed/4294967296*blocks.length)]
  }))).sort((a,b)=>a-b)
  return [a[249],a[9749]]
}
function compare(key,group=paired){
  const q=group.map(p=>({saved:p[key]}))
  const blocks=Array.from({length:6},(_,i)=>group.filter(t=>t.block===i).map(t=>t[key]))
  return {median:med(q,t=>t.saved),wins:count(q,t=>t.saved>0),ten:count(q,t=>t.saved>=10),
    ci:interval(q),byBlock:bootstrap(blocks),blocks:blocks.map(median)}
}
const deltas=Object.fromEntries(['saved','rate','first','probe','memory'].map(k=>[k,compare(k)]))
const t=deltas.saved,ten=t.ten>15&&t.ci[0]>10&&t.byBlock[0]>10
// Exploratory comparisons where every reply reached the same token budget.
const other={}
for(const arm of ['mlx2','mlx4','q4']){
  const sample=list.map(({index})=>{
    const x=find(full,'ours',index),y=find(full,arm,index)
    return {block:x.block,complete:x.complete&&y.complete,saved:100*(1-x.ms/y.ms)}
  })
  if(sample.every(t=>t.complete))other[arm]=compare('saved',sample)
}
const report={other,begin:sessions[0].begin,end:sessions.at(-1).end,lowPower:sessions.map(s=>s.power),
  launches:sessions.length,incomplete:launches.length-sessions.length,metrics,deltas,ten,paired,
  sameText:count(paired,t=>t.sameText),trim:count(paired,t=>t.trim),matched:count(paired,t=>t.matched)}
save('stats.json',JSON.stringify(report,(_,v)=>typeof v==='number'?+v.toFixed(6):v,2)+'\n')
const fields=['arm','block','index','input','n','ms','ttft','probe','tps','footprint','rss','complete','chars']
save('requests.csv',[fields.join(),...full.map(r=>fields.map(k=>r[k]).join())].join('\n')+'\n')
save('answers.json',JSON.stringify(tests.map(([question,expected],i)=>({question,expected,
  responses:Object.fromEntries(arms.map(a=>[a,find(checks,a,i).text]))})),null,2)+'\n')
console.table(metrics)
console.log(deltas,report.sameText,report.trim,report.matched,'pass',ten)
