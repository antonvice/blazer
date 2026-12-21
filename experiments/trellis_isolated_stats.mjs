// Paired questions, with an additional bootstrap that preserves process blocks.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,sum,interval} from './step_stats.mjs'

const dir=process.argv[2]||'research/uzu-packed'
const read=f=>readFileSync(dir+'/'+f,'utf8')
const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
const arms=['prior','lab','uzu'],{list}=JSON.parse(read('sources.json'))
const {suite}=JSON.parse(read('config.json')),lanes=suite==='lanes',layered=lanes||suite==='pulse'||suite==='early',decode=layered||suite==='decode',ffn=decode||suite==='ffn'
const sessions=rows('sessions'),all=rows('chats'),one=rows('one')
const med=(g,f)=>median(g.map(f)),range=a=>[Math.min(...a),Math.max(...a)]
const summary={}
const frames=rows('parity')
assert.equal(frames.length,744)
for(const {task,prompt_tokens,completion_tokens} of JSON.parse(read('reference.json'))){
  const g=frames.filter(r=>r.task===task)
  assert.equal(g.length,completion_tokens+1)
  g.forEach((r,i)=>{
    assert.equal(r.step,i)
    assert.equal(r.pos,prompt_tokens+i)
    assert.equal(r.uzu,g[i+1]?.input??-1)
  })
}
for(const r of frames){
  for(const k of ['conv','state','logits'])assert.deepEqual(r[k],{bad:0,first:-1,rms:0,max:0})
  assert(r.predicted===r.argmax&&(r.uzu<0||r.predicted===r.uzu))
}
summary.parity={frames:frames.length,decisions:frames.filter(r=>r.uzu>=0).length}
assert.equal(summary.parity.decisions,736)
const triples=[]
let next=0
for(const g of Object.values(Object.groupBy(list,t=>t.block))){
  if(!g[0].spare)assert(lanes?g.length===5:g.length===2||g.length===3)
  if(g[0].spare&&next===sessions.length)break
  for(const arm of g[0].order){
    const s=sessions[next]
    assert(s.ok&&s.arm===arm&&s.block===g[0].block&&s.memory.footprint>0)
    if(next)assert(Date.parse(sessions[next-1].end)<=Date.parse(s.begin),'overlap')
    assert(s.exit===0||(arm==='uzu'&&s.signal==='SIGTERM'))
    const calls=a=>a.filter(r=>r.block===s.block&&r.arm===arm)
    for(const a of [all,one]){
      assert.deepEqual(calls(a).map(t=>t.index),g.map(t=>t.index))
      for(const r of calls(a))assert(s.begin<=r.end&&r.end<=s.end)
    }
    next++
  }
  for(const t of g){
    const select=a=>Object.fromEntries(a.filter(r=>r.index===t.index).map(r=>[r.arm,r]))
    const c=select(all),p=select(one)
    assert(c.lab.ids&&c.lab.ids===c.prior.ids)
    if(layered)for(const group of [c,p]){
      assert.equal(group.lab.tokens?.length,64)
      assert.equal(group.lab.tokens,group.prior.tokens)
      assert.equal(group.lab.sha,group.prior.sha)
    }
    for(const k of arms){
      const r=c[k],q=p[k]
      assert(r.input===c.lab.input&&q.input===r.input&&r.input+r.cap<=1024)
      assert(r.cap===t.cap&&r.n<=t.cap&&r.n>0&&r.ttft>0&&r.ms>r.ttft&&r.footprint>0&&r.sha.length===64)
      assert(q.n===1&&q.cap===1&&q.ms>0&&q.ttft>0)
      if(k!=='uzu')assert.equal(q.ids,r.ids)
      if(k==='lab')assert(r.gpu>0&&r.gpu<=r.ms)
      if(r.n>1)assert(Math.abs(r.tps-1000*(r.n-1)/(r.ms-r.ttft))<1e-7)
      r.probe=q.ms
    }
    triples.push({...t,...c,oneMatches:p.lab.sha===p.uzu.sha,long:arms.every(k=>c[k].n>=128)})
  }
}
assert.equal(next,sessions.length)
assert.equal(3*triples.length,all.length)
assert.equal(all.length,one.length)
const stock=read('server.log').split('\n').filter(l=>l.includes('] completed'))
assert(stock.every(l=>l.includes('(0 cached')))
assert.equal(stock.length,2*triples.length+sessions.length/3)
const primary=triples.filter(t=>!t.spare),long=triples.filter(t=>t.long)
assert.equal(primary.length,30)
if(!ffn||triples.length<list.length)assert.equal(long.length,30)
assert.deepEqual(Object.values(Object.groupBy(primary,t=>t.order.join())).map(g=>g.length),Array(6).fill(5))
function blocked(a){
  let seed=9047
  const groups=Object.values(Object.groupBy(a,t=>t.block))
  const samples=Array.from({length:10000},()=>median(groups.flatMap(()=>{
    seed=(Math.imul(1664525,seed)+1013904223)>>>0
    return groups[Math.floor(seed/4294967296*groups.length)].map(t=>t.saved)
  }))).sort((a,b)=>a-b)
  return [samples[249],samples[9749]]
}
function change(g,k,field='ms',ci=false){
  const p=g.filter(t=>t.lab[field]>0&&t[k][field]>0).map(t=>({block:t.block,
    saved:100*(field==='tps'?1:-1)*(t.lab[field]/t[k][field]-1)}))
  if(!p.length)return {n:0}
  const wins=p.filter(t=>t.saved>0).length,paired=med(p,t=>t.saved)
  if(!ci)return {n:p.length,wins,paired}
  const ci95=interval(p)
  const ten=ffn?p.filter(t=>t.saved>=10).length:undefined
  return {n:p.length,wins,ten,paired,ci95,block95:blocked(p),pass:wins>p.length/2&&ci95[0]>0}
}
function score(g,ci=false){
  const r={n:g.length}
  for(const k of arms){
    r[k]={tokens:sum(g,t=>t[k].n)}
    for(const key of ['ms','ttft','probe','tps','footprint','rss','peak'])
      r[k][key]=med(g.filter(t=>t[k][key]!=null),t=>t[k][key])
    if(k==='lab')continue
    const ms=change(g,k,'ms',ci),equal=change(g.filter(t=>t.lab.n===t[k].n),k,'ms',ci)
    r['vs_'+k]={ms,equal,identical:change(g.filter(t=>t.lab.sha===t[k].sha),k,'ms',ci),
      trimEqual:g.filter(t=>t.lab.trim===t[k].trim).length,probe:change(g,k,'probe',ci),
      ttft:change(g,k,'ttft',ci),tps:change(g,k,'tps',ci),gate:ms.pass&&equal.pass}
  }
  return r
}
// Sensitivity only. Match stock log lines by chronological order, counts and clock.
let at=0
const replies=sessions.filter(r=>r.arm==='uzu').flatMap(r=>{
  const count=all.filter(t=>t.block===r.block&&t.arm==='uzu').length
  const part=stock.slice(at+1,at+1+count)
  at+=1+2*count
  return part
})
assert.equal(replies.length,triples.length)
const internal=primary.map((t,i)=>{
  const [,input,seconds,n,rate]=replies[i].match(/prompt (\d+) tok .*ttft ([.\d]+)s, decode (\d+) tok @ ([-.\d]+)/)
  assert(+input===t.uzu.input&&+n===t.uzu.n&&1000*seconds===t.uzu.ttft)
  return {...t,uzu:{...t.uzu,tps:n>1?+rate:null,ms:t.uzu.ttft+(n>1?1000*(n-1)/rate:0)}}
})
summary.clocks={
  remainder:Object.fromEntries(arms.map(k=>[k,med(one.filter(r=>r.arm===k&&r.block<12),r=>r.ms-r.ttft)])),
  stockRate:med(internal,t=>t.uzu.tps),vsStockRate:change(internal,'uzu','tps',true),
  vsStockThroughLastToken:change(internal,'uzu','ms',true)
}
const groups=fn=>Object.fromEntries(Object.entries(Object.groupBy(primary,fn)).map(([k,g])=>[k,score(g)]))
summary.primary=score(primary,true)
summary.long=score(long,true)
summary.byCap=groups(t=>t.cap)
summary.byInput=groups(t=>t.lab.input<=32?'1–32':t.lab.input<=64?'33–64':'65+')
summary.byOrder=groups(t=>t.order.indexOf('lab'))
summary.byBlock=groups(t=>t.block)
summary.load=range(primary.flatMap(t=>arms.map(k=>t[k].load)))
summary.input=range(primary.map(t=>t.lab.input))
summary.languages=Object.keys(Object.groupBy(primary,t=>t.lang))
summary.stops=triples.filter(t=>t.spare||arms.some(k=>t[k].n<t.cap)).map(t=>[t.index,t.cap,...arms.map(k=>t[k].n)])
summary.changes=primary.filter(t=>t.lab.sha!==t.uzu.sha).map(t=>[t.index,t.lab.trim===t.uzu.trim])
summary.oneChanges=primary.filter(t=>!t.oneMatches).map(t=>t.index)
summary.labTokenChanges=primary.filter(t=>t.lab.tokens!==t.prior.tokens).map(t=>t.index)
summary.outsideGpuPct=med(primary,t=>100*(1-t.lab.gpu/t.lab.ms))
summary.outsideGpuMsPerToken=med(primary,t=>(t.lab.ms-t.lab.gpu)/t.lab.n)
summary.budget={}
for(const k of arms){
  const total=sum(primary,t=>t[k].ms),first=sum(primary,t=>t[k].ttft)
  summary.budget[k]={total,first,after:total-first,share:100*first/total,
    medianShare:med(primary,t=>100*t[k].ttft/t[k].ms)}
}
summary.launch={}
for(const arm of arms){
  const s=sessions.filter(r=>r.arm===arm&&r.block<12)
  assert.equal(s.length,lanes?6:12)
  summary.launch[arm]={ready:med(s,r=>r.ready),throughWarm:med(s,r=>r.launch),metal:s[0].metal}
}
summary.isolation={runs:next,questions:triples.length,stockLogs:stock.length,start:sessions[0].begin,end:sessions.at(-1).end}
summary.sensitivity={}
for(const k of ['prior','uzu']){
  const omitting=Object.keys(summary.byBlock).map(b=>change(primary.filter(t=>t.block!==Number(b)),k).paired)
  summary.sensitivity[k]={dropOneBlockRange:range(omitting),blocksWon:Object.values(summary.byBlock).filter(g=>g['vs_'+k].ms.paired>0).length}
}
if(ffn){
  const core=internal.map(t=>({...t,lab:{...t.lab,ms:t.lab.worker,tps:1000*(t.lab.n-1)/(t.lab.worker-t.lab.ttft)}}))
  summary.native={ms:change(core,'uzu','ms',true),tps:change(core,'uzu','tps',true)}
}
if(ffn){
  const {vs_uzu:u,vs_prior:p}=summary.primary
  summary.priorVsUzu=change(primary.map(t=>({...t,lab:t.prior})),'uzu','ms',true)
  const caps=Object.values(summary.byCap)
  if(layered){
    const baseline=primary.map(t=>({...t,lab:t.prior}))
    const native=internal.map(t=>({...t,lab:{...t.prior,ms:t.prior.worker,
      tps:1000*(t.prior.n-1)/(t.prior.worker-t.prior.ttft)}}))
    summary.control={
      equal:change(baseline.filter(t=>t.lab.n===t.uzu.n),'uzu','ms',true),
      ttft:change(baseline,'uzu','ttft',true),
      nativeMs:change(native,'uzu','ms',true),nativeTps:change(native,'uzu','tps',true),
      caps:Object.fromEntries(Object.entries(Object.groupBy(baseline,t=>t.cap)).map(([k,g])=>[k,change(g,'uzu')])),
      freePrefill:baseline.filter(t=>t.lab.ms-t.lab.ttft<=0.9*t.uzu.ms).length
    }
  }
  if(!layered)summary.byTile=groups(t=>{
    const n=(t.lab.input-1)%64+1
    return n>=17&&n<=24?'24':n>=33&&n<=48?'48':'unchanged'
  })
  summary.byWinner=Object.fromEntries(['prior','uzu'].map(k=>[k,{
    with10:primary.filter(t=>t.lab.ms<=0.90*t[k].ms).length,
    fasterDecode10:primary.filter(t=>t.lab.tps>0&&t[k].tps>0&&t.lab.tps>=1.1*t[k].tps).length,
    minmax:range(primary.map(t=>100*(1-t.lab.ms/t[k].ms)))
  }]))
  summary.consistent10=u.ms.ten>15&&u.ms.ci95[0]>10&&u.ms.block95[0]>10&&caps.every(g=>g.vs_uzu.ms.paired>=10)
  summary.promote=!!(p.gate&&u.gate&&!summary.labTokenChanges.length)
  if(suite==='pulse'||suite==='early'){
    assert.equal(sessions.length,36)
    assert.equal(new Set(list.map(r=>r.id)).size,30)
    assert.equal(new Set(list.map(r=>r.hash)).size,30)
    assert.deepEqual(caps.map(t=>t.n),[10,10,10])
    summary.promote=summary.promote&&p.ms.block95[0]>0&&u.ms.block95[0]>0
  }
}
if(decode){
  const savings=(g,k)=>g.map(t=>100*(1-t[k].ms/t.uzu.ms))
  summary.coverage=Object.fromEntries(['prior','lab'].map(k=>{
    const a=savings(primary,k)
    return [k,Array.from({length:31},(_,i)=>a.filter(v=>v>=i-10).length)]
  }))
  const x=primary.filter(t=>t.lab.n>1)
  const gap=t=>t.lab.ms-0.90*t.uzu.ms
  const bill=sum(primary,gap)
  summary.target={
    aggregateGapMs:bill,aggregateMsPerStep:bill/sum(primary,t=>t.lab.n-1),
    pairedMsPerStep:med(x,t=>gap(t)/(t.lab.n-1)),pairs:x.length,
    afterZeroFirst:primary.filter(t=>gap(t)<=t.lab.ttft).length,
    fixedFirst:primary.filter(t=>gap(t)<=t.lab.ttft-t.uzu.ttft).length,
    aggregateSaved:100*(1-summary.budget.lab.total/summary.budget.uzu.total)
  }
}
summary.stages={}
for(const name of layered?[]:decode?['stages-prior','stages-lab']:ffn?['stages-0','stages-7']:['expanded-stages','lean-stages','wide-compare','reg-compare','rot-stages']){
  const group=rows(name)
  summary.stages[name]={}
  for(const n of [1,24,32]){
    const a=group.filter(r=>r.count===n&&r.ms.head)
    const times={}
    for(const op of ['in','out','up','down','head','rotateQ','delta'])times[op]=med(a,r=>r.ms[op])
    times.other=med(a,r=>Object.entries(r.ms).reduce((s,[k,v])=>s+(k in times?0:v),0))
    summary.stages[name][n]=times
  }
}
writeFileSync(dir+'/stats.json',JSON.stringify(summary,null,2)+'\n')
console.log(JSON.stringify(summary.primary))
