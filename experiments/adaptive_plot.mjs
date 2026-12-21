// Rebuild locally from the validated request pairs and operator rotations.
import fs from 'node:fs'
const dir=process.argv[2]
const read=f=>JSON.parse(fs.readFileSync(dir+'/'+f+'.json'))
const summary=read('summary')
const ink='#142f44',teal='#007569',gray='#687f90',pink='#ae472b',purple='#6254a5',line='#dce6ed'
let body
function rect(x,y,w,h,c){
  body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>\n'
}
function label(x,y,t,size=16,c=ink,b=false,align='start'){
  body+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+(b?700:400)+'" text-anchor="'+align+'" fill="'+c+'">'+t+'</text>\n'
}
function start(h,t,subtitle,type='Q4_K_M'){
  body='<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  rect(0,0,1120,h,'white')
  label(40,40,'QWEN3.5-4B    /    APPLE M4    /    '+type,14,teal,true)
  label(40,84,t,31,ink,true)
  label(40,116,subtitle,17,gray)
}
function save(f){
  fs.writeFileSync(dir+'/'+f+'.svg',body+'</g></svg>\n')
}
const pct=x=>(x>0?'+':'')+x.toFixed(1)+'%'
const signed=(k,x)=>k==='decode_tps'?x:-x
const keys=['ttft_ms','decode_tps','ms']
const metrics=['Earlier first text','Faster generation','Less total time']
const topics={bike:'Learning to cycle',neighbors:'Neighbor note',tidal:'Explaining tides',dialogue:'Space comedy',
  budget:'Lunch follow-up',sort:'JavaScript sorting',spanish:'Drawing · Spanish',parcel:'Office message',
  clay:'Pottery · Chinese',coffee:'Coffee follow-up',fable:'Fox story',checklist:'Theater checklist'}
function table(block,labels,title,info,file){
  const bf=block==='bf16'
  const {arms,pairs}=summary[block]
  start(620,title,info,bf?'BF16 TARGET':'Q4_K_M')
  const names=Object.keys(arms)
  const xs=[333,603,866]
  const units=['First text · ms','Decode · tok/s','Complete · seconds']
  units.forEach((t,i)=>label(xs[i],162,t,16,ink,true))
  rect(40,177,1040,1,line)
  const colors=[gray,purple,teal]
  names.forEach((a,i)=>{
    const y=215+i*58
    label(40,y+3,labels[i],18,colors[i],true)
    keys.forEach((k,j)=>{
      const panels=bf?[arms,summary.forward.arms,summary.reverse.arms]:[arms]
      const x=xs[j],value=arms[a][k],scale=124/Math.max(...panels.flatMap(p=>names.map(a=>p[a][k])))
      rect(x,y-10,value*scale,13,colors[i])
      if(bf)for(const order of ['forward','reverse'])
        rect(x+summary[order].arms[a][k]*scale-1,y-14,2,21,ink)
      label(x+211,y+3,k==='ms'?(value/1000).toFixed(2):value.toFixed(j===1?2:0),17,ink,true,'end')
    })
  })
  rect(40,357,1040,1,line)
  metrics.forEach((t,j)=>label(xs[j],390,t,16,ink,true))
  label(40,390,'Paired improvement',16,ink,true)
  pairs.forEach((p,i)=>{
    const y=428+i*38
    label(40,y,labels[names.indexOf(p.arm)]+' vs '+labels[names.indexOf(p.reference)],16,ink,true)
    keys.forEach((k,j)=>{
      const d=signed(k,p[k].pct)
      label(xs[j],y,pct(d),18,d>=0?teal:pink,true)
      label(xs[j]+92,y,p[k].wins+'/'+p.n+' wins',15,gray)
    })
  })
  rect(40,531,1040,1,line)
  label(40,563,bf?'Bars show medians. Thin markers show the two run orders. Only our engine adds a Q4_K_M draft head.':
    'Bars show medians. Each prompt ran three times with each server in a different order.',16,ink,true)
  label(40,593,'Percentages use the median change within pairs. Positive values indicate an improvement.',16,gray)
  save(file)
}
if(summary.unseen){
  table('unseen',['llama.cpp','Fixed 3','Adaptive'],'Does adaptive MTP help on new prompts?',
        'Twelve unseen prompts with 24 output tokens each. One request at a time, with prompt reuse disabled.','q4')
  const {arms,pairs}=summary.unseen
  const p=pairs[1],d=pairs[2]
  start(780,'Where does adaptive MTP win?','Each bar is the median of three comparisons against stock llama.cpp. All bars use the same scale.')
  const tasks=Object.keys(topics)
  const scale=85/Math.max(...keys.flatMap(k=>Object.values(p[k].byTask).map(Math.abs)))
  metrics.forEach((t,j)=>label(215+j*294,160,t,17,ink,true))
  const bars=(y,f,bold=false)=>keys.forEach((k,j)=>{
    const x=307+j*294,v=signed(k,f(k))
    rect(x-89,y-2,178,1,line)
    rect(x+Math.min(0,v*scale),y-9,Math.abs(v)*scale,14,v>=0?teal:pink)
    rect(x,y-14,1,24,gray)
    label(x+167,y+4,pct(v),16,v>=0?teal:pink,bold,'end')
  })
  tasks.forEach((task,i)=>{
    const y=200+34*i
    label(40,y+4,topics[task],16)
    bars(y,k=>p[k].byTask[task])
  })
  rect(40,612,1040,1,line)
  label(40,643,'All pairs vs stock',16,ink,true)
  bars(639,k=>p[k].pct,true)
  label(40,679,'All pairs vs fixed 3',16,ink,true)
  bars(675,k=>d[k].pct,true)
  rect(40,699,1040,1,line)
  label(40,729,'Adaptive won both first text and decode on '+p.joint+'/'+p.n+' pairs against stock. Orange bars mark regressions.',16,ink,true)
  label(40,757,'Fixed 3 uses the same compact draft head with a three-token limit on every eligible pass.',16,gray)
  save('prompts')
}
if(summary.bf16)table('bf16',['llama.cpp','MAX','Adaptive'],'How does our BF16 target compare with MAX?',
  'Twelve prompts, two engine orders and a 24-token budget. One BF16 target resident at a time.','bf16')
if(summary.fused){
  const kernel=read('kernel')
  const modes=['stock','16','32','wide16','wide32']
  const labels=['llama.cpp','8 × 16','8 × 32','16 × 32','32 × 32']
  const times=kernel.ops.filter(r=>r.summary)
  start(710,'Fused Q4_K matrix multiplication','Gate projection on a real 9,216 × 2,560 weight matrix. Each bar shows median time over 15 rotations.')
  label(40,164,'Channels × tokens',16,ink,true)
  times.forEach((r,j)=>{
    const x=253+j*285
    label(x,164,r.n+' prompt tokens',16,ink,true)
    const scale=165/Math.max(...modes.map(k=>r.summary[k].ms))
    modes.forEach((k,i)=>{
      const y=205+i*39
      if(!j)label(40,y,labels[i],17,ink,i===0||k===kernel.tile)
      rect(x,y-13,scale*r.summary[k].ms,14,i===0?gray:k===kernel.tile?teal:'#b8c9d6')
      label(x+242,y,r.summary[k].ms.toFixed(2)+' ms',15,ink,false,'end')
    })
  })
  rect(40,389,1040,1,line)
  label(40,429,'Time to first text in the server',23,ink,true)
  label(40,460,'Four previously used prompts, four rotations. Each change is compared with adaptive MTP alone.',16,gray)
  const candidates=summary.fused.pairs.filter(p=>p.reference==='mtp3-adaptive-q4')
  const scale=185/Math.max(1,...candidates.map(p=>Math.abs(p.ttft_ms.pct)))
  candidates.forEach((p,i)=>{
    const y=505+i*44,d=-p.ttft_ms.pct
    label(40,y,['Early stream','Fused '+labels[modes.indexOf(kernel.tile)],'Smaller first submission'][i],17,ink,true)
    rect(295,y-7,400,1,line)
    rect(495+Math.min(0,d*scale),y-14,Math.abs(d)*scale,15,d>=0?teal:pink)
    rect(495,y-20,1,27,gray)
    label(733,y,pct(d),18,d>=0?teal:pink,true)
    label(880,y,p.ttft_ms.wins+'/'+p.n+' earlier',17,ink)
  })
  rect(40,621,1040,1,line)
  label(40,654,'The teal matrix tile was selected before the server test. All four tiles matched stock exactly in isolation.',16,ink,true)
  label(40,681,'Bottom panel shows paired time savings. Positive means earlier first text. The server generated six tokens.',16,gray)
  save('fused')
}
