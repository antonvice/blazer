import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const a='research/affine-mtp/',read=f=>readFileSync(f,'utf8')
const out=process.argv[2]?process.argv[2]+'/':a
const load=name=>read(out+name+'.jsonl').trim().split('\n').map(JSON.parse)
const rows=load('chats')
const {list}=JSON.parse(read(a+'sources.json')),arms=['base','mtp','mlx']
const eq=(x,y)=>JSON.stringify(x.tokens)===JSON.stringify(y.tokens)
const sum=v=>v.reduce((a,b)=>a+b,0)
const median=v=>{const s=v.slice().sort((a,b)=>a-b),m=s.length>>1;return (s[m]+s[(s.length-1)>>1])/2}
const metric=(v,f)=>median(v.map(f))
const rate=t=>1000*(t.tokens.length-1)/(t.ms-t.first)
const acceptance=t=>100*t.mtp.accepted/t.mtp.attempts
const procs=Array.from(new Set(rows.map(r=>r.pid)),pid=>rows.filter(r=>r.pid===pid))
assert.equal(procs.length,18)
for(const [i,p] of procs.entries()){
  assert.equal(p.length,7)
  assert(p.every(x=>x.arm===p[0].arm&&x.begin===p[0].begin&&x.end===p[0].end&&x.block===Math.floor(i/3)))
  if(i)assert(p[0].begin>=procs[i-1][0].end,'overlapping workers')
}
const orders=Array.from({length:6},(_,i)=>procs.slice(i*3,i*3+3).map(x=>x[0].arm).join(' '))
assert.equal(new Set(orders).size,6)
function trio(key,id){
  const p=Object.fromEntries(arms.map(arm=>[arm,rows.find(r=>r.arm===arm&&r[key]===id)]))
  for(const t of Object.values(p)){
    assert(t&&t.ids===p.base.ids&&t.block===p.base.block&&t.ms>=t.first&&t.first>0)
    if(key==='index')assert(t.tokens.length>=2&&t.tokens.length<=48)
  }
  assert(eq(p.mtp,p.base)&&p.mtp.text===p.base.text,'MTP diverged at '+id)
  assert(p.mtp.mtp.attempts>=p.mtp.mtp.accepted)
  return p
}
const chats=list.map(r=>trio('index',r.index)),checks=Array.from({length:12},(_,i)=>trio('test',i))
let seed=1234
const draw=()=>((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/2**32)
const samples=Array.from({length:10000},()=>Array.from({length:6},()=>Math.floor(draw()*6)))
function paired(v,f){
  const byBlock=Array.from({length:6},(_,i)=>v.filter(p=>p.mtp.block===i).map(f))
  const dist=samples.map(idx=>median(idx.flatMap(i=>byBlock[i]))).filter(Number.isFinite).sort((a,b)=>a-b)
  return {n:v.length,median:metric(v,f),wins:v.filter(p=>f(p)>0).length,atLeast10:v.filter(p=>f(p)>=10).length,
    interval:[.025,.975].map(q=>dist[Math.floor(dist.length*q)])}
}
const stats={orders,power:[...new Set(rows.map(x=>x.power))],languages:[...new Set(list.map(x=>x.lang))],
  input:[Math.min(...chats.map(p=>p.base.input)),metric(chats,p=>p.base.input),Math.max(...chats.map(p=>p.base.input))]}
for(const arm of arms){
  const v=chats.map(p=>p[arm])
  stats[arm]={first_ms:metric(v,t=>t.first),decode_tps:metric(v,rate),total_ms:metric(v,t=>t.ms),
    output:sum(v.map(t=>t.tokens.length)),full:v.filter(t=>t.tokens.length===48).length,
    correct:checks.filter(p=>p[arm].correct).length,same_tokens:chats.filter(p=>eq(p.mtp,p[arm])).length}
  if(arm==='mtp')continue
  const same=chats.filter(p=>p.mtp.tokens.length===p[arm].tokens.length)
  const save=p=>100*(1-p.mtp.ms/p[arm].ms),gain=p=>100*(rate(p.mtp)/rate(p[arm])-1)
  stats[arm].vs={decode:paired(chats,gain),saved:paired(chats,save),first:paired(chats,p=>100*(1-p.mtp.first/p[arm].first)),
    equal_length:paired(same,save),equal_decode:paired(same,gain),
    identical:paired(chats.filter(p=>eq(p.mtp,p[arm])),save),
    blocks:orders.map((_,i)=>metric(chats.filter(p=>p.mtp.block===i),save)),
    dropOneBlock:orders.map((_,i)=>metric(chats.filter(p=>p.mtp.block!==i),save))}
}
const total=f=>sum(chats.map(p=>f(p.mtp))),attempts=total(t=>t.mtp.attempts),accepted=total(t=>t.mtp.accepted)
stats.draft={attempts,accepted,rejected:attempts-accepted,rate:100*accepted/attempts,medianRate:metric(chats,p=>acceptance(p.mtp)),
  verify_ms:total(t=>t.mtp.verify_ms)/attempts,draft_ms:total(t=>t.mtp.draft_ms)/attempts}
const [check,...pairs]=load('projections')
assert(check.checked>0&&pairs.length===16&&pairs.every(p=>p.dispatches===129))
stats.projections={checked:check.checked,separate_ms:metric(pairs,p=>p.separate_ms),fused_ms:metric(pairs,p=>p.fused_ms),
  wins:pairs.filter(p=>p.fused_ms<p.separate_ms).length,saved:metric(pairs,p=>100*(1-p.fused_ms/p.separate_ms))}
writeFileSync(out+'stats.json',JSON.stringify(stats,(_,v)=>typeof v==='number'?+v.toFixed(4):v,2)+'\n')
console.log(stats.mtp,stats.draft,stats.mlx.vs.saved)
