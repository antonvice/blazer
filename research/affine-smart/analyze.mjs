// Pair on the original input IDs. Keep natural EOS, including every short reply.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
const a='research/affine-smart/',out=process.argv[2]?process.argv[2]+'/':a
const json=f=>JSON.parse(readFileSync(f,'utf8'))
const lines=f=>readFileSync(out+f+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
const manifest=existsSync(out+'sources.json')?out+'sources.json':a+'sources.json'
const {list,sha256}=json(manifest),rows=lines('chats')
const single=!!rows[0].memory
const launches=Map.groupBy(rows,r=>r.begin)
let end=0
for(const [start,run] of launches){
  assert(start>=end)
  if(single)assert(run.length===1&&run[0].memory.level===1)
  end=run[0].end
  assert(end>start&&run.every(r=>r.pid===run[0].pid&&r.end===end&&r.arm===run[0].arm&&r.block===run[0].block))
}
const pairs=[]
for(const [index,group] of Map.groupBy(rows,t=>t.index)){
  const src=list.find(t=>t.index===index),p=Object.fromEntries(group.map(t=>[t.arm,t]))
  assert(group.length===2&&p.mlx&&p.adaptive&&p.mlx.ids===p.adaptive.ids)
  const block=p.mlx.block
  assert.equal(group[0].arm,block%2?'adaptive':'mlx')
  for(const t of group){
    assert(t.block===block&&t.limit===src.limit&&t.lang===src.lang&&t.manifest===sha256)
    assert(t.tokens.length<=t.limit&&t.input+t.limit<=1024&&t.ms>=t.first&&t.first>0)
  }
  const {mtp:m}=p.adaptive
  assert(m.accepted<=m.attempts&&m.rows>=32770&&m.rows<=41992)
  assert(!m.stop_after||m.stop_after<=p.adaptive.tokens.length+1)
  pairs.push({...p,block,index,limit:src.limit,lang:src.lang})
}
const caps=[128,256,512],eligible=pairs.filter(p=>Math.min(p.adaptive.tokens.length,p.mlx.tokens.length)>=128)
const extended=eligible.length===36
const long=extended?eligible.filter(p=>p.block>=2):eligible
for(const cap of caps){
  const actual=pairs.filter(p=>p.limit===cap),frozen=list.slice(single?3:0).filter(t=>t.limit===cap)
  assert.deepEqual(actual.map(p=>p.index),frozen.slice(0,actual.length).map(p=>p.index))
  assert.equal(long.filter(p=>p.limit===cap).length,10)
  assert.equal(eligible.slice(0,30).filter(p=>p.limit===cap).length,10)
}
const sum=xs=>xs.reduce((x,y)=>x+y,0)
const med=vs=>{const s=vs.slice().sort((x,y)=>x-y),m=s.length>>1;return s.length?(s[m]+s[(s.length-1)>>1])/2:null}
const rate=t=>1000*(t.tokens.length-1)/(t.ms-t.first)
const gain=p=>100*(rate(p.adaptive)/rate(p.mlx)-1)
const saved=p=>100*(1-p.adaptive.ms/p.mlx.ms)
const equal=p=>p.adaptive.tokens.length===p.mlx.tokens.length
const identical=p=>JSON.stringify(p.adaptive.tokens)===JSON.stringify(p.mlx.tokens)
function tokenCosts(p){
  const t=p.adaptive,m=t.mtp,tail=t.tokens.length-m.stop_after
  // Isolate the tail only on full, single-chunk requests. A multi-chunk
  // prompt can include earlier draft work in draft_ms and a stop adds an EOS call.
  const remainder=t.ms-t.first-m.draft_ms-m.verify_ms-sum(m.single_us)/1000
  return {probe:med(m.single_us)/1000,tail:remainder/tail}
}
let seed=4101
function paired(ps,f,interval=false){
  const values=ps.map(f)
  const result={n:ps.length,median:med(values),wins:values.filter(v=>v>0).length,over10:values.filter(v=>v>=10).length}
  if(interval&&ps.length){
    const blocks=[...Map.groupBy(ps,p=>p.block).values()].map(b=>b.map(f))
    const draw=()=>blocks[Math.floor(blocks.length*((seed=(Math.imul(1664525,seed)+1013904223)>>>0)/2**32))]
    const dist=Array.from({length:10000},()=>med(Array.from({length:blocks.length},draw).flat())).sort((a,b)=>a-b)
    result.interval=[dist[250],dist[9750]]
  }
  return result
}
function summarize(ps,interval=false){
  const result={}
  for(const name of ['adaptive','mlx']){
    const r=ps.map(p=>p[name]),n=r.map(t=>t.tokens.length)
    result[name]={first:med(r.map(t=>t.first)),tps:med(r.map(rate)),ms:med(r.map(t=>t.ms)),
      output:sum(n),medianLength:med(n),full:r.filter(t=>t.tokens.length===t.limit).length}
  }
  const ms=ps.map(p=>p.adaptive.mtp),hits=sum(ms.map(t=>t.accepted)),passes=sum(ms.map(t=>t.attempts))
  return {...result,decode:paired(ps,gain,interval),first:paired(ps,p=>100*(1-p.adaptive.first/p.mlx.first),interval),
    equalLength:paired(ps.filter(equal),saved,interval),identical:paired(ps.filter(identical),saved),
    attempts:passes,hits,acceptance:100*hits/passes,shutdown:ms.filter(m=>m.stop_after).length,
    rows:med(ms.map(t=>t.rows)),shutdownAt:med(ms.filter(t=>t.stop_after).map(t=>t.stop_after)),
    draftMs:sum(ms.map(t=>t.draft_ms))/passes,verifyMs:sum(ms.map(t=>t.verify_ms))/passes}
}
const sampled=lines('load'),begin=rows.find(r=>r.block===(extended?2:0)).begin
const load=sampled.filter(t=>t.time>=begin-1000).map(t=>t.load1),input=long.map(p=>p.mlx.input)
const stats={manifest:sha256,launches:launches.size,requests:rows.length,power:[...new Set(rows.map(t=>t.power))],
  selected:long.map(p=>p.index),
  afterShutdown:sum(long.map(p=>p.adaptive.mtp.stop_after?p.adaptive.tokens.length-p.adaptive.mtp.stop_after:0)),
  load:[Math.min(...load),med(load),Math.max(...load)],inputs:[Math.min(...input),med(input),Math.max(...input)],
  languages:[...new Set(long.map(p=>p.lang))],main:summarize(long,true),
  caps:caps.map(limit=>({limit,...summarize(long.filter(p=>p.limit===limit))})),
  original:summarize(pairs.filter(p=>p.block<(single?30:10)&&p.adaptive.tokens.length>1&&p.mlx.tokens.length>1)),
  early:pairs.filter(p=>!eligible.includes(p)).map(p=>[p.index,p.limit,p.adaptive.tokens.length,p.mlx.tokens.length]),
  byOrder:[0,1].map(i=>paired(long.filter(p=>p.block%2===i),gain))}
const costs=long.filter(({adaptive:t})=>t.input<=64&&t.tokens.length===t.limit&&t.mtp.stop_after>0&&t.mtp.stop_after<t.limit).map(tokenCosts)
stats.costs={n:costs.length,initialMs:med(costs.map(t=>t.probe)),estimatedTailMs:med(costs.map(t=>t.tail))}
if(single){
  stats.pressure={launches:launches.size,nonNormalAfter:rows.filter(t=>t.memory.after!==1).length,waitMs:sum(rows.map(t=>t.memory.waitMs))}
  // Exploratory sensitivity checks. The primary analysis always retains all eligible pairs.
  stats.byThird=[0,1,2].map(i=>paired(long.slice(i*10,i*10+10),gain))
  stats.normalAfter=paired(long.filter(p=>p.mlx.memory.after===1&&p.adaptive.memory.after===1),gain)
  stats.withoutLargestChange=paired(long.filter(p=>Math.abs(gain(p))!==Math.max(...long.map(p=>Math.abs(gain(p))))),gain)
}
if(extended){
  stats.first30=summarize(eligible.slice(0,30),true)
  stats.beforePause=summarize(eligible.slice(0,6))
  stats.prePauseLoad=med(sampled.filter(t=>t.time<begin-1000).map(t=>t.load1))
}
if(existsSync(out+'probe.jsonl')){
  stats.probes={}
  for(const [task,[warm,...v]] of Map.groupBy(lines('probe'),p=>p.task)){
    assert(warm.pass===-1&&v.length===20)
    stats.probes[task]={checked:warm.checked,count:warm.count,prior:med(v.map(p=>p.prior_ms)),current:med(v.map(p=>p.new_ms)),
      saved:paired(v,p=>100*(1-p.new_ms/p.prior_ms))}
  }
}
writeFileSync(out+'stats.json',JSON.stringify(stats,(_,v)=>typeof v==='number'?+v.toFixed(4):v,2)+'\n')
console.log(stats.main,stats.probes)
