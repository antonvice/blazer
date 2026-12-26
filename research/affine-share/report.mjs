// node research/affine-share/report.mjs, with librsvg installed.
import assert from 'node:assert/strict'
import {readFileSync, writeFileSync, existsSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {resolve} from 'node:path'
const here=fileURLToPath(new URL('.',import.meta.url))
const out=resolve(process.argv[2]??here)
process.chdir(out)
const read = f => readFileSync(f, 'utf8').trim()
const records = f => read(f+'.jsonl').split('\n').map(JSON.parse)
const median = a => {
  const b = a.toSorted((x,y)=>x-y)
  assert(b.length && b.every(x=>x>0 && Number.isFinite(x)))
  return (b[b.length>>1]+b[(b.length-1)>>1])/2
}
const runs = ['mlx-a','mojo-a','mojo-b','mlx-b','group','group-doc','scalar','compact-a','compact-b',
              'adaptive-scalar','adaptive-a','adaptive-b']
let last=0
const load = {}
for(const run of runs) {
  const s = read(run+'-load.log').split('\n').map(line=>line.split(' ').map(Number))
  const [begin,,,start] = s[0], [end,,,stop] = s.at(-1)
  assert(begin>=last && end>begin && stop>=start)
  last=end
  load[run] = {begin,end,samples:s.length,elevated:s.filter(x=>x[1]>1).length,
    critical:s.filter(x=>x[1]===4).length,swapouts:stop-start,
    peak_bytes:Number(read(run+'.log').match(/(\d+)\s+peak memory footprint/)[1])}
}
const lengths = [8192,16384,32768,49152,65536]
const docs=records('document')
assert.deepEqual(docs.map(x=>x.kv),lengths)
const manifest=JSON.parse(read(here+'../affine-long/sources.json')).prompts
const id=manifest['65536'].ids
assert(docs.every(x=>x.ids===id))
const scalar=records('scalar').concat(records('adaptive-scalar'))
assert.equal(scalar.length,80)
assert.equal(scalar.filter(x=>x.position+x.attention===66560).length,4)
const maxError=Math.max(...scalar.filter(x=>x.values).map(x=>x.relative_l2))
assert(maxError<.005)
const checks=['screen','packed','group','group-doc','mojo-a','mojo-b','compact-a','compact-b','adaptive-a','adaptive-b']
for(const f of checks)for(const x of records(f))
  assert(Object.values(x.relative_l2).every(z=>Number.isFinite(z)&&z<=.005))
const ref=records('compact-check')
for(const f of ['reference','group-check','compact-check','adaptive-check']) {
  const rows=records(f)
  assert.deepEqual(rows.map(x=>x.kv),lengths)
  for(const x of rows)for(const [op,v] of Object.entries(x.relative_l2))
    if(op!=='mlx')assert(v<.005)
}
const doc = (name,n)=>records(name).find(x=>x.position+x.q===n)
const results=lengths.map(n=>{
  const wall={}
  for(const op of ['mlx','nativeStrip','vecQuad','twinStrip','vecTwin','worker','compact']){
    const series=['a','b'].map(run=>{
      if(op==='mlx')return records('mlx-'+run).find(x=>x.kv===n).ms
      const f=(['worker','compact'].includes(op)?'compact-':'mojo-')+run
      return doc(f,n).wall_ms[op]
    })
    assert(series.every(a=>a.length===(op==='compact'||op==='worker'?6:8)))
    wall[op]={pass:series.map(median),pooled:median(series.flat())}
  }
  for(const op of ['adaptiveControl','adaptive']){
    const series=['a','b'].map(run=>doc('adaptive-'+run,n).wall_ms[op==='adaptive'?'adaptive':'worker'])
    assert(series.every(a=>a.length===6))
    wall[op]={pass:series.map(median),pooled:median(series.flat())}
  }
  const error=ref.find(x=>x.kv===n).relative_l2
  error.adaptive=records('adaptive-check').find(x=>x.kv===n).relative_l2.adaptive
  return {n,wall,relative_l2:error}
})
// Compare each screen only to its own nativeStrip reference.
const screens=[]
for(const file of ['screen','packed','mojo-a','mojo-b','group-doc','compact-a','compact-b','adaptive-a','adaptive-b']){
  const r=doc(file,65536), times=r.wall_ms??r.ms
  const base=median(times.worker??times.nativeStrip)
  for(const [op,v] of Object.entries(times))if(!['nativeStrip','worker'].includes(op))
    screens.push({file,op,base,ms:median(v),saved:100*(1-median(v)/base)})
}
const historical=[records(here+'../affine-flash/combined')[0],records(here+'../affine-flash/controls').find(x=>x.arm==='mlx')]
assert(historical.every(x=>x.ids===id&&x.n===65536))
assert.deepEqual(historical[0].tokens,historical[1].tokens)
const full=historical.map(({arm,first,peak})=>({arm,first,peak}))
const stats={results,screens,load,maxError,previous_request:full,requests:{}}
for(const r of results)console.log(r.n,...Object.entries(r.wall).map(([name,x])=>name+' '+x.pooled.toFixed(1)))
console.table(screens.map(x=>[x.file,x.op,x.saved.toFixed(1)]))

const dark='#122330',ink='#233846',muted='#526978',orange='#bc4917',teal='#007763',blue='#3066ba',faint='#d9e2e6'
let svg=''
function text(x,y,s,size=20,fill=ink,weight=400,anchor='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+fill+'" font-weight="'+weight+'" text-anchor="'+anchor+'">'+s+'</text>'
}
function box(x,y,w,h,color){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="3" fill="'+color+'"/>'
}
function start(title,caption){
  svg=''
  text(46,47,'BLAZER     /     QWEN3.5-4B    ·    4-BIT     /     M4 MACBOOK AIR    ·    LOW POWER MODE',17,muted,700)
  text(45,106,title,39,dark,700)
  text(46,150,caption,21,muted)
}
function save(name,h){
  writeFileSync(name+'.svg','<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="'+h+'" font-family="Helvetica Neue,Arial,sans-serif"><rect width="100%" height="100%" fill="#fbfbf8"/>'+svg+'</svg>')
  execFileSync('rsvg-convert',['-w','1600',name+'.svg','-o',name+'.png'])
}
start('How fast is one attention layer as the cache grows?',
  'Median wall time for the last 128 queries at each position in one 65,536-token document. Lower is better.')
const ops=[['mlx','MLX SDPA',blue],['worker','Blazer default',muted],['compact','Blazer compact',teal]]
for(const [j,[key,label,color]] of ops.entries()){
  box(49+302*j,186,26,15,color)
  text(86+302*j,201,label,20,color,700)
}
text(1215,201,'milliseconds',19,muted,400,'end')
const max=Math.ceil(Math.max(...results.flatMap(r=>ops.map(([op])=>r.wall[op].pooled)))/100)*100
const sy=360/max
for(let t=0;t<=max;t+=100){
  const y=607-t*sy
  box(90,y,1132,1,faint)
  text(76,y+6,t,17,muted,400,'end')
}
for(const [i,r] of results.entries()){
  const mid=202+i*226
  for(const [j,[op,,color]] of ops.entries()){
    const x=mid+(j-1)*62, t=r.wall[op].pooled
    box(x-23,607-t*sy,46,t*sy,color)
    text(x,597-t*sy,Math.round(t),19,color,700,'middle')
  }
  text(mid,642,r.n/1024+'K',21,ink,700,'middle')
}
text(47,697,'MLX ran 16 calls per length. Each Blazer path ran 12. Both sweeps reversed position order on the second pass.',19)
text(47,729,'Separate processes on a busy Mac. Includes gating. Excludes cache construction, other layers and token generation.',19,muted)
save('attention',764)

start('What changed at the end of the document?',
  'Time saved per 64K attention call against the control in each test. Positive values favor the candidate.')
const names={shareV:'Share values',shareKV:'Share keys + values',shareEight:'Eight SIMD groups',loopStrip:'Unroll score loop',
 vecStrip:'Packed KV',vecQuad:'Packed KV + unroll',twinStrip:'Pair Q heads',vecTwin:'Pair + pack',
 group8:'Grouped · 8 splits',group32:'Grouped · 32 splits',compact:'Compact + fused gate',adaptive:'Adaptive + fused gate'}
const tests=screens.filter(x=>!x.file.endsWith('-b'))
const maxMove=Math.max(10,...screens.map(r=>Math.abs(r.saved)))
const scale=300/maxMove
text(46,203,'INPUT',16,muted,700)
text(224,203,'MOJO KERNEL',16,muted,700)
text(790,203,'NO CHANGE',16,ink,700,'middle')
text(1208,203,'SAVED',16,ink,700,'end')
let y=240
for(const row of tests){
  const second=screens.find(x=>x.file===row.file.replace('-a','-b')&&x.op===row.op&&x.file!==row.file)
  for(const [j,v] of (second?[row,second]:[row]).entries()){
    const raw=['packed','screen'].includes(v.file)
    const label=raw?'Synthetic':second?'Document '+(j?'B':'A'):'Document'
    text(47,y+6,label,18,muted)
    text(224,y+6,names[v.op],20,ink,500)
    const color=v.saved>=0?teal:orange
    const w=Math.abs(v.saved)*scale
    box(v.saved>=0?790:790-w,y-9,Math.max(.6,w),18,color)
    text(1208,y+6,(v.saved>0?'+':'')+v.saved.toFixed(1)+'%',20,color,700,'end')
    y+=36
  }
  if(['shareEight','vecStrip','group32'].includes(row.op))y+=6
}
box(790,218,1.4,y-233,ink)
text(46,y+20,'Each bar compares medians within a rotation. Synthetic inputs use GPU time. Document inputs use wall time.',19)
text(46,y+51,'Compact and adaptive use the default worker as control. Other tests use the fused kernel. All trials include system contention.',18,muted)
save('experiments',y+81)

start('Memory, latency and numerical agreement',
  'The complete 64K request and the new attention tests answer different questions.')
text(46,204,'EARLIER WHOLE REQUEST     /     ONE RUN PER ENGINE     /     32 MATCHING OUTPUT TOKENS',17,muted,700)
for(const [i,[title,field,unit,precision,color]] of [
  ['Time to first token','first',1e3,1,orange],['Peak process footprint','peak',1e9,2,teal]].entries()){
  const x=46+i*610
  text(x,252,title,25,ink,700)
  for(const [j,r] of full.entries()){
    const y=282+j*58
    text(x,y+20,['Blazer','MLX-LM'][j],20,ink,600)
    const w=306*r[field]/Math.max(...full.map(x=>x[field]))
    box(x+110,y,w,25,j===0?color:blue)
    text(x+540,y+20,(r[field]/unit).toFixed(precision)+(i?' GB':' s'),20,ink,600,'end')
  }
}
box(45,408,1187,1,faint)
text(46,451,'NEW ATTENTION TESTS     /     NO END-TO-END TIMING',17,muted,700)
text(46,504,'Maximum attention scratch',25,ink,700)
text(46,538,'Allocated once across layers, 128 queries',19,muted)
for(const [i,n] of [128,32].entries()){
  text(46,590+i*55,['Default','Compact'][i],19,ink,600)
  box(156,571+i*55,n*2.35,24,i?teal:muted)
  text(582,590+i*55,n+' MiB',20,ink,600,'end')
}
text(655,504,'Relative error vs float64',25,ink,700)
text(655,538,'Eight rows at 64K, all 16 query heads',19,muted)
for(const [i,k] of ['mlx','compact'].entries()){
  text(655,590+i*55,['MLX','Compact'][i],19,ink,600)
  const err=ref.at(-1).relative_l2[k]
  box(762,571+i*55,err*54500,24,i?teal:blue)
  text(1197,590+i*55,(err*100).toFixed(3)+'%',20,ink,600,'end')
}
text(46,705,'The 96 MiB saving concerns one scratch buffer. Adaptive uses 65 MiB when the document exceeds 32K.',19,muted)
save('memory',740)

start('Where does a smaller buffer save time?',
  'Each dot compares six calls per path in the same process. The vertical line marks the default worker.')
const anchor=615, axis=12.5
for(const n of [-30,-20,-10,0,10,20,30,40]){
  box(anchor+n*axis,250,1.5,354,n===0?ink:faint)
  text(anchor+n*axis,236,(n>0?'+':'')+n+'%',19,ink,500,'middle')
}
text(260,194,'Slower',18,orange,600)
text(1117,194,'Faster',18,teal,600,'end')
for(const [i,r] of results.entries()){
  const mid=284+69*i
  text(48,mid+7,r.n/1024+'K',25,ink,700)
  for(const [j,key] of ['compact','adaptive'].entries()){
    const y=mid-13+j*26
    const w=r.wall, color=j?blue:teal
    const xs=w[key].pass.map((t,k)=>anchor+axis*100*(1-t/w[j?'adaptiveControl':'worker'].pass[k]))
    text(124,y+6,j?'Adaptive':'Compact',17,color,500)
    const lo=Math.min(...xs),hi=Math.max(...xs)
    box(lo,y-1.5,hi-lo,3,color)
    for(const x of xs)svg+='<circle cx="'+x+'" cy="'+y+'" r="7" fill="'+color+'"/>'
  }
}
text(47,651,'At 8K–32K the two settings use identical code. At 48K and 64K, adaptive switches from 8 to 32 partitions.',20)
text(47,688,'Compact reserves at most 32 MiB. Adaptive can use 65 MiB. The default reserves up to 128 MiB.',19,muted)
text(47,720,'These are attention calls on real layer inputs. Complete requests and model loading are outside the timer.',19,muted)
save('partitions',756)

const namesFull={flash:'Default',compact:'Compact',adaptive:'Adaptive',mlx:'MLX-LM'}
let previousEnd=0
for(const [src,size] of [['whole8',8],['whole64',64],['reverse8',8],['repeat64',64]]){
  if(!existsSync(src+'.jsonl'))continue
  const rs=records(src), ref=(src==='repeat64'?records('whole64'):rs).find(r=>r.arm==='mlx')
  assert(ref&&rs.length>=2&&new Set(rs.map(r=>r.arm)).size===rs.length)
  const samples=read(src+'-load.log').split('\n').map(row=>{
    const fields=row.split(/\s+/).map(Number)
    return {pressure:fields[1],swap:fields.at(-1)}
  })
  const busy=samples.filter(s=>s.pressure>1).length, swaps=samples.at(-1).swap-samples[0].swap
  const data=rs.map(r=>{
    assert(r.ids===manifest[size*1024].ids && r.n===size*1024 && r.power===1 && r.limit===32)
    assert(r.begin<r.end && r.begin>=previousEnd && r.first>0 && r.ms>r.first && r.peak>0)
    previousEnd=r.end
    assert.equal(r.tokens.length,32)
    let prefix=0
    while(prefix<ref.tokens.length&&r.tokens[prefix]===ref.tokens[prefix])prefix++
    return {arm:r.arm,first_s:r.first/1000,total_s:r.ms/1000,gb:r.peak/1e9,output:r.tokens.length,prefix,
      tok_s:1000*(r.tokens.length-1)/(r.ms-r.first),first_vs_mlx_pct:100*(r.first/ref.first-1),peak_saved_pct:100*(1-r.peak/ref.peak)}
  })
  stats.requests[src.startsWith('whole')?size:src]={data,samples:samples.length,busy,swaps}
  if(!src.startsWith('whole'))continue
  start('Complete '+size+'K requests on the M4','One warm request per worker in launch order. Times include tokenization. Model loading is outside the timer.')
  const items=[['First token','first_s',' s'],['Full request','total_s',' s'],['Peak process','gb',' GB']]
  for(const [j,[name,key,unit]] of items.entries()){
    const x=183+356*j
    text(x,220,name,23,ink,700)
    const max=Math.max(...data.map(r=>r[key]))
    for(const [i,r] of data.entries()){
      const y=267+75*i, color=({flash:muted,mlx:blue,compact:teal,adaptive:orange})[r.arm]
      if(!j)text(46,y+21,namesFull[r.arm],20,color,700)
      box(x,y,204*r[key]/max,28,color)
      text(x+321,y+21,r[key].toFixed(j===2?2:1)+unit,21,color,600,'end')
    }
  }
  const y=278+75*rs.length
  text(46,y,'Matching prefix vs MLX-LM    /    '+data.filter(r=>r.arm!=='mlx').map(r=>namesFull[r.arm]+' '+r.prefix+'/'+ref.tokens.length+' tokens').join('     ·     '),21,ink,600)
  text(46,y+44,'Memory pressure elevated on '+busy+' of '+samples.length+' samples. '+(swaps?'System swapouts increased by '+swaps.toLocaleString('en-US')+'.':'No additional system swapouts.'),19,muted)
  text(46,y+76,'Other applications shared the GPU. One observation per route cannot establish a sustained speed advantage.',19,muted)
  save(src,y+112)
  if(size===64){
    const run=rs.find(r=>r.arm==='adaptive')
    const delta=run.progress.map(([n,t],i)=>{
      assert.equal(n,2048*(i+1))
      return t-(i?run.progress[i-1][1]:0)
    })
    assert.equal(delta.length,32)
    assert(Math.abs(run.progress.at(-1)[1]-run.first/1000)<0.1)
    const quarters=[0,1,2,3].map(i=>delta.slice(i*8,i*8+8).reduce((s,t)=>s+t))
    const goal=(run.first-ref.first)/1000
    stats.requests[size].quarters_s=quarters
    start('Where Blazer spent the wait for the first token',
      'Each bar is 2,048 more tokens of the same document. Recorded wall time includes other work on the GPU.')
    const height=300/Math.max(...delta)
    for(const [i,q] of quarters.entries()){
      const x=48+i*298, fill=i<2?teal:blue
      text(x,214,(16*i)+'–'+(16*(i+1))+'K',20,muted,600)
      text(x,257,q.toFixed(1)+' s',30,fill,700)
      for(let k=0;k<8;k++){
        const t=delta[8*i+k]
        box(x+k*35,610-height*t,30,height*t,fill)
        text(x+k*35+15,601-height*t,Math.round(t),15,ink,500,'middle')
      }
    }
    text(48,654,'Seconds per block     /     Adaptive uses 8 partitions after 4K and switches to 32 beyond 32K.',20)
    text(48,703,'The final 32K took '+((quarters[2]+quarters[3])/run.progress.at(-1)[1]*100).toFixed(1)+'% of prefill time. MLX-LM reached the first token '+Math.abs(goal).toFixed(1)+' s '+(goal>0?'earlier.':'later.'),21,ink,600)
    text(48,742,'The first block includes tokenization. The last includes the output head. The timestamps do not separate GPU kernels.',18,muted)
    save('blocks',780)
  }
}
if(stats.requests.reverse8){
  const arms=['flash','compact','mlx']
  const rounds=[stats.requests[8],stats.requests.reverse8]
  assert.deepEqual(rounds[0].data.map(r=>r.arm),arms)
  assert.deepEqual(rounds[1].data.map(r=>r.arm),arms.toReversed())
  assert.deepEqual(records('whole8').at(-1).tokens,records('reverse8')[0].tokens)
  const max=Math.max(...rounds.flatMap(t=>t.data.map(r=>r.total_s)))
  start('Same 8K prompt, opposite launch orders','The first pass preceded the full 64K trials. The second followed them. Each row is one warm request.')
  text(48,212,'ENGINE',17,muted,700)
  text(214,212,'TIME TO FIRST TOKEN + GENERATION',17,muted,700)
  for(const [j,key] of ['FIRST','TOTAL','PEAK'].entries())text(965+j*122,212,key,17,muted,700,'end')
  for(const [i,arm] of arms.entries()){
    const color={flash:muted,compact:teal,mlx:blue}[arm]
    const top=265+i*130
    text(48,top+28,namesFull[arm],21,color,700)
    for(const [j,t] of rounds.entries()){
      const r=t.data.find(x=>x.arm===arm),y=top+j*48
      text(181,y+7,j?'B':'A',19,muted,700)
      box(216,y-14,r.total_s/max*620,28,faint)
      box(216,y-14,r.first_s/max*620,28,color)
      text(965,y+7,r.first_s.toFixed(1)+' s',21,ink,500,'end')
      text(1087,y+7,r.total_s.toFixed(1)+' s',21,ink,500,'end')
      text(1209,y+7,r.gb.toFixed(2)+' GB',21,ink,500,'end')
    }
  }
  text(48,656,'A   ·   Default → Compact → MLX-LM',21,ink,600)
  text(640,656,'B   ·   MLX-LM → Compact → Default',21,ink,600)
  text(48,700,'All workers used the same weights. '+rounds.flatMap(t=>t.data).filter(x=>x.prefix===32).length+'/6 replies matched the 32 MLX-LM tokens. GPU contention varied.',20,muted)
  save('orders',738)
}
if(stats.requests.repeat64){
  const runs=records('repeat64'), [test,base]=runs
  assert.deepEqual(runs.map(x=>x.arm),['adaptive','flash'])
  const series=runs.map(r=>{
    assert.equal(r.progress.length,32)
    assert(Math.abs(r.progress.at(-1)[1]-r.first/1000)<.1)
    return r.progress.map(([n,t],i)=>{
      assert.equal(n,2048*(i+1))
      return t-(i?r.progress[i-1][1]:0)
    })
  })
  const pct=100*(1-test.first/base.first)
  const diff=series[1].map((x,i)=>x-series[0][i])
  const stat=stats.requests.repeat64
  stat.saved_first_pct=pct
  stat.saved_total_pct=100*(1-test.ms/base.ms)
  stat.saved_peak_mb=(base.peak-test.peak)/1e6
  stat.seconds_saved_by_quarter=[0,1,2,3].map(i=>diff.slice(i*8,i*8+8).reduce((s,x)=>s+x))
  const names=['Adaptive A','MLX-LM','Adaptive B','Default']
  const all=[...stats.requests[64].data,...stat.data]
  start('Four complete 64K requests on the same Mac',
    'Launch order, top to bottom. An 8K control between the two pairs showed a large shift in background load.')
  const scales=['first_s','gb'].map(k=>355/Math.max(...all.map(r=>r[k])))
  text(234,216,'TIME TO FIRST TOKEN',17,muted,700)
  text(760,216,'PEAK PROCESS FOOTPRINT',17,muted,700)
  for(const [i,r] of all.entries()){
    const y=250+i*81, color=[orange,blue,teal,muted][i]
    text(49,y+23,names[i],22,ink,600)
    box(234,y,r.first_s*scales[0],29,color)
    text(690,y+22,(r.first_s/60).toFixed(2)+' min',20,color,600,'end')
    box(760,y,r.gb*scales[1],29,color)
    text(1232,y+22,r.gb.toFixed(2)+' GB',20,color,600,'end')
  }
  box(48,400,1179,1,faint)
  text(48,607,'Adaptive A and B use identical settings. The default uses 32 partitions above 16K and a separate gate.',20)
  text(48,648,'One worker at a time. Unrelated inference and system activity varied. First-token time excludes model loading.',19,muted)
  save('comparison',684)
  start('Adaptive versus default on the 64K repeat',
    'Seconds per 2,048 additional tokens. Adaptive ran first. Default ran second. Both processed the same input.')
  const scale=310/Math.max(...series.flat())
  for(const [j,row] of series.entries()){
    const color=[teal,muted][j]
    box(52+j*307,191,26,15,color)
    text(88+j*307,207,['Adaptive','Default'][j]+'   '+(runs[j].first/1000).toFixed(1)+' s',21,color,600)
    for(const [i,v] of row.entries())box(80+36*i+14*j,588-v*scale,13,v*scale,color)
  }
  for(let t=0;t<=310/scale;t+=20){
    box(77,588-t*scale,1150,1,faint)
    text(64,595-t*scale,t,17,muted,500,'end')
  }
  for(let i=0;i<4;i++){
    const x=219+i*288
    text(x,625,(i*16)+'–'+(i*16+16)+'K',21,ink,700,'middle')
    const t=stat.seconds_saved_by_quarter[i]
    text(x,668,Math.abs(t).toFixed(1)+' s '+(t>=0?'saved':'longer'),20,t>=0?teal:orange,600,'middle')
  }
  text(51,729,'Change per quarter relative to default. A single pair cannot separate dispatch policy from variation in system load.',19,muted)
  save('repeat',764)
}
writeFileSync('stats.json',JSON.stringify(stats,null,2)+'\n')
