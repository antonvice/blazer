// Rebuild charts and statistics from the captured request rows. No server required.
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import assert from 'node:assert/strict'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const rows=readFileSync('runs.jsonl','utf8').trim().split('\n').map(JSON.parse)
const pairs=rows.filter(r=>r.engine==='stock'&&r.label!=='Warmup').map(s=>
  [s,rows.find(r=>r.label===s.label&&r.engine==='blazer')])
assert.equal(pairs.length,30)
const sum=a=>a.reduce((s,x)=>s+x,0)
const median=a=>{const b=a.slice().sort((x,y)=>x-y);return (b[(b.length-1)>>1]+b[b.length>>1])/2}
const f=x=>x.toFixed(2),pct=x=>(100*x).toFixed(1)+'%',GiB=2**30
const metrics=[
  ['First token','seconds',r=>r.ttft/1000],
  ['Decode','tokens / second',r=>r.tps,true],
  ['Whole reply','seconds',r=>r.ms/1000],
  ['Resident memory','peak GiB',r=>r.peakRSS/GiB],
  ['Physical footprint','peak GiB',r=>r.peakFoot/GiB],
  ['Process disk reads','GiB per request',r=>r.diskBytes/GiB],
  ['Prompt speed','tokens / second',r=>r.timings.prompt_per_second,true],
  ['Before first token','GiB read',r=>r.promptIO/GiB],
  ['After first token','GiB read',r=>(r.diskBytes-r.promptIO)/GiB]]
function summarize(group){
  const result={n:group.length}
  for(const [name,,get,high] of metrics){
    const [s,b]=[0,1].map(k=>median(group.map(p=>get(p[k]))))
    const ratios=group.map(([x,y])=>get(y)/get(x))
    const wins=ratios.filter(t=>high?t>1:t<1).length
    const ten=ratios.filter(t=>high?t>=1.1:t<=0.9).length
    result[name]={stock:s,blazer:b,medianChange:b/s-1,pairedChange:median(ratios)-1,wins,ten}
  }
  return result
}
const summary={all:summarize(pairs),normalPressure:summarize(pairs.filter(([s,b])=>s.pressure===1&&b.pressure===1))}
for(const n of [128,256,512])summary[n]=summarize(pairs.filter(([r])=>r.cap===n))
for(const side of [0,1])summary[side?'blazerFirst':'stockFirst']=summarize(pairs.filter(([r])=>r.side===side))
const matched=k=>pairs.filter(([s,b])=>s[k]===b[k]).length
summary.matches=Object.fromEntries(['inputHash','output','outputHash','answer','traceHash'].map(k=>[k,matched(k)]))
for(const i of [0,1]){
  const data=pairs.map(p=>p[i]),total=get=>sum(data.map(get))
  summary[data[0].engine]={
    inputs:[Math.min(...data.map(r=>r.input)),median(data.map(r=>r.input)),Math.max(...data.map(r=>r.input))],
    belowCap:data.filter(r=>r.output<r.cap).map(r=>[r.label,r.output]),
    generated:total(r=>r.output),streamed:total(r=>r.streamIds),pressure:data.filter(r=>r.pressure>1).length,
    seconds:total(r=>r.ms/1000),readsGiB:total(r=>r.diskBytes/GiB),
    peakFootGiB:Math.max(...data.map(r=>r.peakFoot/GiB)),peakRSSGiB:Math.max(...data.map(r=>r.peakRSS/GiB)),
    loadSeconds:median(rows.filter(r=>r.engine===data[0].engine&&r.label==='Warmup').map(r=>r.loadMs/1000))}
}
const total=fn=>sum(pairs.map(([,b])=>fn(b.stats,b.pred,b)))
const hits=total(s=>s.hits),misses=total(s=>s.misses),batchHits=total(s=>s.batch_hits),batchMiss=total(s=>s.batch_misses)
const batch=total(s=>s.batch_bytes)/GiB,single=total(s=>s.uploaded)/GiB-batch
const batchSec=total(s=>s.batch_us)/1e6,singleSec=total(s=>s.upload_us)/1e6-batchSec
const guesses=total((s,p)=>p.guessed_bytes)/GiB,used=total((s,p)=>p.used_bytes)/GiB
summary.experts={batch,single,batchSec,singleSec,batchRate:batch/batchSec,singleRate:single/singleSec,
  batchHitRate:batchHits/(batchHits+batchMiss),singleHitRate:(hits-batchHits)/(hits+misses-batchHits-batchMiss),
  retained:total(s=>s.retained)/total(s=>s.prior_request),guesses,used,shared:total((s,p)=>p.shared_bytes)/GiB,
  aligned:total((s,p)=>p.aligned_bytes)/GiB,loadShare:(batchSec+singleSec)/summary.blazer.seconds}
const cache=readFileSync('residency.csv','utf8').trim().split('\n').slice(1).map(r=>r.split(',').slice(2).map(Number))
assert.equal(cache.length,pairs.length)
const [oldBatch,oldSingle,newBatch,newSingle]=[0,1,2,3].map(i=>sum(cache.map(r=>r[i]))/GiB)
assert.equal(newBatch,batch)
assert.equal(newSingle,single)
summary.replay={oldBatch,oldSingle,newBatch,newSingle,change:(batch+single)/(oldBatch+oldSingle)-1,
  fewer:cache.filter(([a,b,c,d])=>a+b>c+d).length}
writeFileSync('summary.json',JSON.stringify(summary,null,2)+'\n')
console.log(summary.matches,summary.experts,summary.replay)
for(const [name] of metrics){
  const r=summary.all[name]
  console.log(name,f(r.stock),f(r.blazer),pct(r.medianChange),r.wins,r.ten)
}

const ink='#102d3b',gray='#496370',paper='#f1f6f7',line='#cfdbdf',blue='#5b589c',teal='#007a72',rust='#ac481d'
let svg=''
function box(x,y,w,h,fill,r=0){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'"/>'}
function label(x,y,text,size=21,color=ink,bold=false,anchor='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+(bold?700:400)+'" text-anchor="'+anchor+'">'+text+'</text>'
}
function dot(x,y,color){svg+='<circle cx="'+x+'" cy="'+y+'" r="7" fill="'+color+'"/>'}
function header(title){
  svg=''
  box(0,0,1600,160,ink)
  label(50,43,'BLAZER    /    QWEN4 35B A3B    /    M4 MACBOOK AIR    /    32 GiB',21,'#92ded1',true)
  label(50,103,title,46,'white',true)
  label(50,139,'Heretic v3   ·   UD-Q4_K_XL   ·   36.24 GB GGUF   ·   8 GiB expert cache   ·   One engine loaded at a time',22,'#dbe7eb')
}
function key(x,y,c,name){dot(x,y-7,c);label(x+19,y,name,21,ink,true)}
function save(file,h){
  const doc='<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="'+h+'" font-family="Helvetica Neue, Arial, sans-serif"><rect width="100%" height="100%" fill="white"/>'+svg+'</svg>'
  execFileSync('rsvg-convert',['-o',file+'.png'],{input:doc})
}
header('30 matched chats with 36.24 GB of model files')
key(59,208,blue,'llama.cpp · mapped experts')
key(423,208,teal,'Blazer · experimental streaming')
label(1545,208,'Medians across chats    /    128, 256 and 512 token limits',21,gray,false,'end')
for(const [i,[name,unit,,high]] of metrics.slice(0,6).entries()){
  const x=45+510*(i%3),y=243+302*Math.floor(i/3)
  const {stock,blazer,medianChange:d,wins}=summary.all[name]
  box(x,y,486,278,paper,14)
  label(x+24,y+42,name,29,ink,true)
  label(x+24,y+73,unit+'    /    '+(high?'higher':'lower')+' is better',20,gray)
  for(const [j,v] of [stock,blazer].entries()){
    const w=327*v/Math.max(stock,blazer)
    box(x+24,y+99+46*j,w,30,j?teal:blue,4)
    label(x+457,y+124+46*j,f(v),25,j?teal:blue,true,'end')
  }
  const good=high?d>0:d<0
  label(x+24,y+222,pct(Math.abs(d))+(d<0?' lower':' higher'),26,good?teal:rust,true)
  label(x+24,y+254,'Blazer ahead on '+wins+' of 30 chats',20,gray)
}
label(50,889,'Prompts were 65–183 tokens. Timing starts with a tokenized request and excludes model loading and warm-up.',22,ink)
label(50,925,'Resident memory includes mapped pages. Physical footprint is the macOS process charge. Disk reads are per-process counters.',21,gray)
label(50,960,'Unsloth llama.cpp 963971fd8   ·   Metal   ·   32-token microbatches   ·   Greedy sampling   ·   Six blocks in alternating order',20,gray)
save('comparison',994)

header('Every request, paired by prompt')
key(57,208,blue,'llama.cpp')
key(246,208,teal,'Blazer · experimental streaming')
label(1540,208,'Sorted by input length    /    Each line connects two runs of the same chat',21,gray,false,'end')
label(49,272,'Chat',24,ink,true)
label(359,272,'In / Out',21,gray,true,'end')
const ordered=pairs.slice().sort(([a],[b])=>a.input-b.input)
for(const [i,[s]] of ordered.entries()){
  const y=322+37*i
  if(i%2===0)box(32,y-26,1536,36,paper,4)
  label(48,y,s.label,20,ink,true)
  label(359,y,s.input+' / '+s.output,19,gray,false,'end')
}
for(const [i,[name,unit,get]] of metrics.slice(0,3).entries()){
  const x=411+i*391,w=337
  const max=Math.max(...pairs.flat().map(get))
  const step=i===1?1:5,end=Math.ceil(max/step)*step
  label(x,253,name+'  ·  '+(i===1?'tok/s':'s'),23,ink,true)
  for(let tick=0;tick<=2;tick++){
    const u=x+w*tick/2
    label(u,287,end*tick/2,18,gray,false,'middle')
    box(u,296,1,1109,line)
  }
  for(const [j,[s,b]] of ordered.entries()){
    const y=315+37*j,l=x+w*get(s)/end,r=x+w*get(b)/end
    box(Math.min(l,r),y-2,Math.abs(l-r),4,'#a6b6bd',2)
    dot(l,y,blue);dot(r,y,teal)
  }
  label(x,1444,summary.all[name].ten+'/30 ahead by at least 10%',20,teal,true)
}
label(48,1444,'In / Out counts tokens',19,gray)
label(48,1496,'Lower times and higher tokens/s are better. The whole reply includes the wait for the first token.',21,gray)
save('pairs',1532)

header('Where the expert cache helps, and what it costs')
const e=summary.experts
label(52,217,'Blazer    /    experimental policy, 30 requests',25,ink,true)
key(985,217,blue,'Multiple tokens')
key(1270,217,teal,'Single token')
for(const [i,[name,a,b,unit]] of [
  ['Resident hits',e.batchHitRate*100,e.singleHitRate*100,'%'],
  ['Weight payload',batch,single,' GiB'],
  ['Time in upload calls',batchSec,singleSec,' s'],
  ['Payload per upload second',e.batchRate,e.singleRate,' GiB/s']
].entries()){
  const y=257+i*100
  label(52,y+38,name,23,ink,true)
  for(const [j,v] of [a,b].entries()){
    const w=v/(i===0?100:Math.max(a,b))*915,c=j?teal:blue
    box(415,y+j*37,w,26,c,4)
    label(429+w,y+j*37+21,(i===3?f(v):v.toFixed(1))+unit,22,c,true)
  }
}
box(45,676,1510,188,paper,14)
label(70,717,'Same routes, previous vs new residency policy',25,ink,true)
for(const [i,[name,a,b]] of [['Multiple tokens',oldBatch,batch],['Single token',oldSingle,single],['Total',oldBatch+oldSingle,batch+single]].entries()){
  const x=70+i*490
  label(x,760,name+'   /   GiB of required weights',20,gray)
  label(x,806,a.toFixed(1)+'  →  '+b.toFixed(1),30,ink,true)
  label(x,840,pct(Math.abs(1-b/a))+(b<a?' less':' more'),21,b<a?teal:rust,true)
}
label(50,914,'Multiple-token calls cover prompt batches. Single-token calls include decode and any one-token prompt tails.',21,gray)
label(50,949,'Hits count distinct layer lookups. Upload timing includes waiting for workers and copying into the cache. It excludes GPU compute.',20,gray)
label(50,984,'Rates measure delivered weights per upload second. Policy comparison replays the recorded routes and reproduces the live totals.',20,gray)
save('experts',1020)

// Keep the isolated upload comparison visually distinct from the held-out suite.
const dev=readFileSync('upload.csv','utf8').trim().split('\n').slice(1).map(r=>r.split(','))
assert.equal(dev.length,4)
header('Isolating the shared Metal upload on four earlier chats')
key(57,207,blue,'Staged upload')
key(327,207,teal,'Worker copy into shared Metal memory')
label(1544,207,'Same routes and residency rule',21,gray,false,'end')
for(const [i,[title,index]] of [['Batch upload calls',8],['First token',6],['Whole reply',4]].entries()){
  const x=320+414*i
  const series=dev.map(r=>[+r[index],+r[index+1]].map(v=>v/(index===8?1e6:1000)))
  const [a,b]=[0,1].map(k=>median(series.map(r=>r[k])))
  label(x,278,title+'  /  s',24,ink,true)
  label(x,333,pct(1-b/a)+' lower',34,teal,true)
  label(x,373,'Median   '+f(a)+' → '+f(b),22,gray)
  const max=Math.max(...series.flat())
  for(const [j,values] of series.entries()){
    const y=422+j*82
    if(!i){
      label(50,y+21,dev[j][0],24,ink,true)
      label(50,y+46,dev[j][3]+' tokens',18,gray)
    }
    for(const [k,v] of values.entries()){
      const w=v/max*305
      box(x,y+28*k,w,18,k?teal:blue,3)
      label(x+w+10,y+16+28*k,f(v),18,ink,true)
    }
  }
}
label(50,787,'Development check only    /    Two requests in each order    /    The 30 new chats are separate',22,ink,true)
label(50,824,'Both runs used SSD reads and the original eviction rule. The email ended after 70 tokens. Both engines returned identical text.',20,gray)
save('upload',862)
