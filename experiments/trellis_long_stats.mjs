// A comparison unit is a question, including both engines and any early EOS.
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {median,interval,sum} from './step_stats.mjs'

const dir=process.argv[2]||'research/uzu-long'
const read=f=>readFileSync(dir+'/'+f,'utf8')
const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
const {list}=JSON.parse(read('sources.json')),data=rows('chats')
const quant=(a,f)=>median(a.map(f))
const pairs=[]
for(const {index,first,cap,lang,spare} of list){
  if(!data.length&&spare)break
  const [a,b]=data.splice(0,2)
  assert(a&&b&&a.index===index&&b.index===index&&a.arm===first&&a.arm!==b.arm)
  assert.equal(a.input,b.input)
  for(const r of [a,b]){
    assert.equal(r.cap,cap)
    assert(r.n>0&&r.n<=cap&&r.ms>r.ttft&&r.ttft>0&&r.sha.length===64)
    assert(Math.abs(r.tps-1000*(r.n-1)/(r.ms-r.ttft))<1e-6)
  }
  const [lab,uzu]=first==='lab'?[a,b]:[b,a]
  assert(lab.ids&&lab.gpu&&uzu.arm==='uzu')
  pairs.push({index,first,cap,lang,spare,lab,uzu,match:a.sha===b.sha,equal:a.n===b.n,long:Math.min(a.n,b.n)>=128})
}
assert(!data.length)
const primary=pairs.filter(p=>!p.spare),long=pairs.filter(p=>p.long)
assert(primary.length===30&&long.length===30)
const caps=[128,256,512]
const stats=group=>{
  if(!group.length)return {n:0}
  const stat={n:group.length,matched:group.filter(p=>p.match).length,equal:group.filter(p=>p.equal).length,
    full:group.filter(p=>p.lab.n===p.cap&&p.uzu.n===p.cap).length,
    tokens:['lab','uzu'].map(k=>sum(group,p=>p[k].n))}
  for(const k of ['ms','ttft','tps']){
    const g=k==='tps'?group.filter(p=>p.lab.n>1&&p.uzu.n>1):group
    if(!g.length)continue
    const delta=g.map(p=>({saved:100*(p.lab[k]/p.uzu[k]-1)}))
    stat[k]={lab:quant(g,p=>p.lab[k]),uzu:quant(g,p=>p.uzu[k]),wins:delta.filter(x=>k==='tps'?x.saved>0:x.saved<0).length,
      pairedChangePct:quant(delta,x=>x.saved),ci95:g.length>1?interval(delta):null}
  }
  return stat
}
const final=dir.endsWith("/final")
const trials=f=>rows((final?"../":"")+f)
const sme=trials("sme"),mojo=trials("mojo")
assert(sme.length===16&&mojo.length===24&&sme.concat(mojo).every(r=>r.equal))
const hybrid=sme.filter(r=>r.sme).map(lab=>({lab,control:sme.find(r=>!r.sme&&r.task===lab.task&&r.round===lab.round)}))
const ablation=k=>({sme:quant(hybrid,p=>p.lab[k]),metal:quant(hybrid,p=>p.control[k]),
  wins:hybrid.filter(p=>p.lab[k]<p.control[k]).length})
const results={primary:stats(primary),long:stats(long),byCap:caps.map(n=>stats(primary.filter(p=>p.cap===n))),
  equal:stats(primary.filter(p=>p.equal)),exact:stats(primary.filter(p=>p.match)),
  first:['lab','uzu'].map(a=>stats(primary.filter(p=>p.first===a))),
  language:Object.fromEntries(Object.entries(Object.groupBy(primary,p=>p.lang)).map(([k,v])=>[k,v.length])),
  inputRange:[Math.min(...primary.map(p=>p.lab.input)),Math.max(...primary.map(p=>p.lab.input))],
  loadRange:[Math.min(...pairs.flatMap(p=>[p.lab.load,p.uzu.load])),Math.max(...pairs.flatMap(p=>[p.lab.load,p.uzu.load]))],
  load:['lab','uzu'].map(a=>quant(primary,p=>p[a].load)),
  gpuSharePct:100*quant(primary,p=>p.lab.gpu/p.lab.ms),
  sme:{ttft:ablation('ttft_ms'),ms:ablation('ms'),kernelMs:quant(hybrid,p=>p.lab.sme_ms)},
  mojo:[2,8,9,10].map(rows=>({rows,decodeMs:quant(mojo.filter(r=>r.rows===rows),r=>r.decode_ms)}))}
writeFileSync(dir+'/stats.json',JSON.stringify(results,null,2)+'\n')

const ink='#162b3f',muted='#4d6478',blue='#1863af',orange='#b34b17',line='#d7e0e9'
let svg=''
function rect(x,y,w,h,color){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+color+'"/>'}
function label(x,y,s,size=17,color=ink,align='start',weight=400){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" text-anchor="'+align+'" fill="'+color+'" font-weight="'+weight+'">'+s+'</text>'
}
function chart(title,sub,h){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="'+h+'" font-family="Helvetica Neue,Arial,sans-serif">'
  rect(0,0,1120,h,'#fafcfe')
  label(40,44,title,29,ink,'start',700)
  label(40,78,sub,18,muted)
}
function save(name){
  const path=dir+'/'+name
  writeFileSync(path+'.svg',svg+'</svg>\n')
  execFileSync('rsvg-convert',['-w','1680',path+'.svg','-o',path+'.png'])
}
function point(x,y,c){svg+='<circle cx="'+x+'" cy="'+y+'" r="5.3" fill="'+c+'"/>'}
function legend(y){
  point(845,y-6,orange);label(859,y,'Lab + SME')
  point(980,y-6,blue);label(994,y,'Uzu 0.7.5')
}
const tag=final?'Corrected INT8 attention':'First build'
chart('Qwen3.5-4B-S on Apple M4   /   '+tag,'Warm medians for 30 real chat prompts. Each group has 10 prompts at the indicated reply target.',565)
legend(118)
for(const [i,[title,k,scale]] of [['First token · seconds ↓','ttft',1000],['Decode · tokens/s ↑','tps',1],['Full reply · seconds ↓','ms',1000]].entries()){
  const x=40+i*360
  label(x,152,title,21,ink,'start',600)
  const max=Math.max(...results.byCap.flatMap(r=>[r[k].lab,r[k].uzu]))
  for(const [j,r] of results.byCap.entries()){
    let y=185+j*96
    label(x,y,caps[j]+' target',16,muted)
    for(const [arm,c] of [['lab',orange],['uzu',blue]]){
      const n=r[k][arm],w=n*240/max
      rect(x,y+8,w,16,c);label(x+w+8,y+22,(n/scale).toFixed(k==='ttft'?2:1),17,c)
      y+=24
    }
  }
}
rect(40,466,1040,1,line)
label(40,499,'Lab wins out of 30     ·     First token  '+results.primary.ttft.wins+'     ·     Decode  '+results.primary.tps.wins+'     ·     Full reply  '+results.primary.ms.wins+'     ·     Identical text  '+results.primary.matched,20,ink,'start',600)
label(40,535,'Backend first-token times. Decode excludes token one and includes HTTP overhead. Full reply uses client time.',16,muted)
save('overview')

chart('Decode speed for each pair   /   '+tag,'Ordered by reply target, then by run order. The numbers on the right show actual reply lengths.',1110)
legend(116)
const max=2*Math.ceil(Math.max(...primary.flatMap(r=>[r.lab.tps,r.uzu.tps]))/2)
const axis=n=>205+n*612/max
label(40,148,'Target',16,muted);label(115,148,'Row',16,muted);label(866,148,'Lab / Uzu',16,muted);label(1004,148,'Text',16,muted)
for(let n=0;n<=max;n+=max>20?4:2){
  rect(axis(n),163,1,870,line)
  label(axis(n),148,n,16,muted,'middle')
}
let y=181
for(const cap of caps){
  label(40,y+6,cap,19,ink,'start',600)
  for(const p of primary.filter(p=>p.cap===cap)){
    const a=axis(p.lab.tps),b=axis(p.uzu.tps)
    label(115,y+5,p.index,16,muted)
    rect(Math.min(a,b),y-1,Math.abs(a-b),2,'#98a9b7')
    point(a,y,orange);point(b,y,blue)
    label(866,y+5,p.lab.n+' / '+p.uzu.n,16)
    label(1004,y+5,p.match?'Same':'Differs',16,p.match?'#13745d':muted)
    y+=28
  }
  y+=8
  rect(40,y-18,1040,1,line)
}
label(40,1081,'Tokens/s, higher is better. Row IDs refer to OpenAssistant validation. Text compares SHA-256 of the full reply.',17,muted)
save('pairs')

if(!final){
chart('Which kernel choices helped?','Calibration prompts only. Warm worker medians in milliseconds. Shorter bars are better within each panel.',460)
for(const [i,[title,names,values,note]] of [
  ['First token',['Metal only','SME gate/up'],[results.sme.ttft.metal,results.sme.ttft.sme],'4 prompts × 2 orders, 4 reply tokens'],
  ['Decode per token',['Expanded ×2','Packed ×4','Bias once ×4','Lookup ×4'],results.mojo.map(r=>r.decodeMs),'3 prompts × 2 orders, 8 reply tokens']
].entries()){
  const x=40+i*540
  label(x,138,title,22,ink,'start',600)
  values.forEach((n,j)=>{
    const w=270*n/Math.max(...values),y=190+50*j
    label(x,y,names[j],17)
    rect(x+128,y-17,w,20,j?orange:blue);label(x+139+w,y,n.toFixed(1),17)
  })
  label(x,394,note,17,muted)
}
label(40,431,'SME ran only in prefill. Expanded weights decode two rows together. Packed variants decode four.',16,muted)
save('kernels')
}
if(final){
  const e=JSON.parse(read('../evidence.json'))
  chart('Mojo GPU decompression   /   two places to do the work','Separate calibration trials on the M4. Shorter bars are better. These are medians, with paired wins below.',469)
  for(const [i,[title,names,values,note]] of [
    ['Model load · seconds',['CPU','Mojo GPU'],[e.loadMs.cpu/1000,e.loadMs.mojo/1000],
      'Mojo loaded faster in '+e.loadMs.wins+' of 4 paired starts.'],
    ['Warm decode · ms/token',['Hash ×4','Paired ×4','Expanded ×2'],[e.directMs.hash4,e.directMs.pair4,e.bestMs.expanded],
      'Paired won '+e.directMs.wins+'/6 vs hash and '+e.bestMs.wins+'/6 vs expanded.']
  ].entries()){
    const x=40+i*540
    label(x,143,title,22,ink,'start',600)
    values.forEach((v,j)=>{
      const w=265*v/Math.max(...values),y=192+54*j
      label(x,y,names[j],17)
      rect(x+124,y-17,w,20,j===1?orange:blue);label(x+135+w,y,v.toFixed(i?1:2),17)
    })
    label(x,370,note,18,ink,'start',600)
  }
  rect(40,400,1040,1,line)
  label(40,435,'Both loaders produced the same 4.20 GB of signed weights. The expanded path reads them directly during decode.',16,muted)
  save('mojo')
}
