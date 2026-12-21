import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,sum} from '../../experiments/step_stats.mjs'
const root=new URL('./',import.meta.url)
const read=f=>readFileSync(new URL(f+'.jsonl',root),'utf8').trim().split('\n').map(JSON.parse)
const by=(a,k)=>Object.groupBy(a,t=>t[k])
const med=(a,k)=>median(a.map(t=>t[k]))
const stats={profile:{},screen:{},calibration:{},workers:{},paired:{}}
const stages=read('stages').filter(r=>r.count===1),steps=read('steps')
assert.equal(stages.length,96)
const fused=read('fused').filter(r=>r.count===1)
assert.equal(fused.length,32)
assert(stages.every(r=>r.dispatches===355)&&fused.every(r=>r.dispatches===259))
const times=Object.fromEntries(Object.keys(stages[0].ms).map(k=>[k,median(stages.map(t=>t.ms[k]))]))
const total=sum(Object.values(times),v=>v)
for(const [k,v] of Object.entries(times))stats.profile[k]={ms:v,percent:100*v/total}
stats.gpuStepMs=median(steps.filter(t=>t.tokens===1).map(t=>1000*(t.gpu_end-t.gpu_start)))
stats.gapMs=median(steps.flatMap((t,i)=>t.tokens===1?[1000*(t.gpu_start-steps[i-1].gpu_end)]:[]))
const trials=['screen','screen2','screen3'].flatMap(read)
assert.equal(trials.length,1575)
assert(trials.every(t=>!t.bad&&t.ms>0))
for(const [role,g] of Object.entries(by(trials,'role'))){
  const timed=by(g.filter(t=>t.pass>=0),'op'),base=timed.a
  stats.screen[role]={bytes:base[0].bytes}
  for(const [op,rows] of Object.entries(timed)){
    assert.equal(rows.length,42)
    assert(rows.every((t,i)=>t.pass===base[i].pass))
    const ratio=rows.map((t,i)=>t.ms/base[i].ms)
    stats.screen[role][op]={ms:med(rows,'ms'),saved:100*(1-median(ratio)),wins:ratio.filter(x=>x<1).length}
  }
}
const cal=read('cal')
assert.equal(cal.length,16)
assert.equal(new Set(cal.map(r=>r.logits)).size,1)
for(const g of Object.values(by(cal,'i')))assert.equal(new Set(g.map(r=>JSON.stringify(r.tokens))).size,1)
for(const [arm,g] of Object.entries(by(cal.filter(t=>t.i),'arm'))){
  stats.calibration[arm]={gap:median(g.flatMap(t=>t.gaps)),rate:median(g.map(t=>32000/(t.ms-t.first)))}
}
const all=read('chats')
assert.equal(all.length,90)
const orders=new Set()
for(let i=0;i<all.length;i+=5){
  const group=all.slice(i,i+5)
  assert(group.every(t=>t.arm===all[i].arm&&t.pid===all[i].pid&&t.end===all[i].end&&t.begin===all[i].begin&&t.end>t.begin))
  if(i)assert(all[i-1].end<=all[i].begin)
  if(i%15===0)orders.add([i,i+5,i+10].map(j=>all[j].arm).join(' '))
}
assert.equal(orders.size,6)
stats.power=[...new Set(all.map(t=>t.power))]
for(const g of Object.values(Object.groupBy(all,t=>t.index??'check'+t.test))){
  assert.equal(g.length,3)
  assert.equal(new Set(g.map(t=>t.ids)).size,1)
  assert.equal(new Set(g.map(t=>t.arm)).size,3)
}
const chats=all.filter(r=>r.index!=null)
for(const t of chats){
  assert(t.ms>t.first&&t.first>0&&t.tokens.length>1)
  t.rate=1000*(t.tokens.length-1)/(t.ms-t.first)
}
for(const [arm,g] of Object.entries(by(chats,'arm'))){
  assert.equal(g.length,18)
  stats.workers[arm]={first:med(g,'first'),ms:med(g,'ms'),rate:med(g,'rate'),
    count48:g.filter(r=>r.tokens.length===48).length,correct:all.filter(t=>t.arm===arm&&t.correct).length}
}
// Resample whole three-chat blocks, since each process serves all three.
function compare(list,metric){
  const groups=Object.values(by(list,'block'))
  let seed=42
  const pct=list.map(metric)
  const boot=Array.from({length:10000},()=>median(groups.flatMap(()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0
    return groups[Math.floor(seed/2**32*groups.length)].map(metric)
  }))).sort((a,b)=>a-b)
  return {median:median(pct),wins:pct.filter(v=>v>0).length,interval:[boot[249],boot[9749]]}
}
for(const arm of ['old','mlx']){
  const pairs=chats.filter(r=>r.arm==='new').map(x=>({x,y:chats.find(t=>t.arm===arm&&t.index===x.index),block:x.block}))
  const matched=pairs.filter(({x,y})=>x.tokens.length===y.tokens.length)
  stats.paired[arm]={count:matched.length,
    decodeGain:compare(matched,({x,y})=>100*(x.rate/y.rate-1)),
    saved:compare(matched,({x,y})=>100*(1-x.ms/y.ms)),
    firstSaved:compare(pairs,({x,y})=>100*(1-x.first/y.first)),
    sameTokens:pairs.filter(({x,y})=>JSON.stringify(x.tokens)===JSON.stringify(y.tokens)).length}
}
const same=read('pair')
assert.equal(same.length,36)
const local=[]
for(let i=0;i<same.length;i+=2){
  const [a,b]=same.slice(i,i+2)
  assert(a.index===b.index&&a.candidate!==b.candidate&&a.candidate===!!(i%4))
  assert.deepEqual(a.tokens,b.tokens)
  assert.deepEqual(a.tokens,chats.find(t=>t.index===a.index&&t.arm==='old').tokens)
  const [x,y]=a.candidate?[a,b]:[b,a]
  local.push({x,y,block:i/2})
}
stats.sameProcess={decodeGain:compare(local,({x,y})=>100*((y.ms-y.first)/(x.ms-x.first)-1)),
  saved:compare(local,({x,y})=>100*(1-x.ms/y.ms))}
const replay=read('replay')
assert.equal(replay.length,99)
for(const g of Object.values(by(replay,'chat')))assert(g.length===33&&g.every((r,i)=>r.step===i))
const dec=replay.filter(r=>r.step)
stats.replay={steps:dec.length}
for(const key of ['ms','gpu']){
  const ratios=dec.map(r=>r.new[key]/r.old[key])
  stats.replay[key]={old:median(dec.map(r=>r.old[key])),next:median(dec.map(r=>r.new[key])),
    saved:100*(1-median(ratios)),wins:ratios.filter(r=>r<1).length}
}
stats.lookup={}
for(const [minimum,g] of Object.entries(by(read('lookup'),'minimum'))){
  assert.equal(new Set(g.map(t=>t.index)).size,18)
  const count=k=>sum(g,r=>r[k])
  stats.lookup[minimum]={trials:count('trials'),accepted:count('accepted'),proposed:count('proposed'),
    baselineSteps:count('steps'),idealSteps:count('ideal'),gain:100*(count('steps')/count('ideal')-1)}
}
writeFileSync(new URL('stats.json',root),JSON.stringify(stats,(_,v)=>typeof v==='number'?+v.toFixed(4):v,2)+'\n')
