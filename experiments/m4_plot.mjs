// Reproduce the figures using Node and the checked JSON only.
import fs from 'node:fs'
const d=process.argv[2]
const json=f=>JSON.parse(fs.readFileSync(d+'/'+f+'.json','utf8'))
const s=json('summary'), gpu=json('gpu/summary')
const navy='#152e44', gray='#496276', light='#d8e3e9', green='#00796f', violet='#6651ac', amber='#b34e20', blue='#276aa1'
let svg=[]
function txt(x,y,t,size=17,c=navy,w=400,a='start'){
  svg.push(`<text x="${x}" y="${y}" font-size="${size}" fill="${c}" font-weight="${w}" text-anchor="${a}">${t}</text>`)
}
function line(x,y,u,v,c=light,w=1){
  svg.push(`<path d="M${x} ${y} L${u} ${v}" stroke="${c}" stroke-linecap="round" stroke-width="${w}"/>`)
}
function dot(x,y,c,r=5){
  svg.push(`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}" stroke="white" stroke-width="1.4"/>`)
}
function bar(x,y,w,h,c) {
  svg.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}"/>`)
}
function start(title,sub,h){
  svg=[`<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="${h}"><rect width="100%" height="100%" fill="white"/><g font-family="Helvetica Neue,Arial,sans-serif">`]
  txt(40,39,'APPLE M4    /    QWEN3.5-4B',14,green,700)
  txt(40,79,title,30,navy,700)
  txt(40,109,sub,17,gray)
}
function finish(file){
  fs.writeFileSync(d+'/'+file+'.svg',svg.join('\n')+'\n</g></svg>\n')
}
const percent=v=>(v>0?'+':'')+v.toFixed(1)+'%'
const coords=(num,lo,hi,x0,x1)=>x0+(x1-x0)*(num-lo)/(hi-lo)
start('What a GPU launch costs','Median microseconds per operation across six launches of the benchmark. Lower is faster.',618)
const g=gpu.times
const ops=[['marker','One scalar write'],['copy','64 MiB buffer copy'],['stock','Stock Metal FFN'],['mojo','Mojo FFN'],['striped','Mojo FFN · striped']]
const ceil=Math.ceil(Math.max(...Object.values(g).map(v=>v.us))/1000)*1000
const gx=v=>coords(v,0,ceil,262,759)
for(let i=0;i<=5;i++){
  const t=ceil*i/5
  line(gx(t),176,gx(t),458)
  txt(gx(t),483,t.toLocaleString('en-US'),14,gray,400,'middle')
}
dot(267,145,navy)
txt(282,150,'Wait after each call',15,navy,600)
dot(489,145,green)
txt(504,150,'Wait after eight',15,green,600)
txt(871,150,'One · µs',15,navy,600,'end')
txt(1029,150,'Eight · µs/call',15,green,600,'end')
ops.forEach(([key,name],i)=>{
  const y=201+i*58, a=g[key+1].us,b=g[key+8].us
  txt(40,y+6,name,18,navy,600)
  line(gx(a),y,gx(b),y,'#b4c8d1',4)
  dot(gx(a),y,navy,7)
  dot(gx(b),y,green,7)
  txt(871,y+6,Math.round(a).toLocaleString('en-US'),18,navy,600,'end')
  txt(1029,y+6,Math.round(b).toLocaleString('en-US'),18,green,600,'end')
})
line(40,505,1040,505)
txt(40,534,'Copy throughput reached a median '+g.copy8.gbps.toFixed(1)+' GB/s with eight calls queued, counting both reads and writes.',17,navy,600)
txt(40,562,'FFN covers the two projections and SwiGLU for one captured layer. Times include submission and waiting.',16,gray)
txt(40,587,'Queued calls reuse resident data. A chat request has token dependencies and cannot assume this reduction.',16,gray)
finish('dispatch')

start('Where speculative decoding spends time','Mean observed milliseconds per generated token after first text. Same Q4 head, one draft token per step.',572)
const p=s.profile.arms
const mtp=[['native-q4','Ordinary decode'],['mtp1-small-q4','MTP · default'],['mtp1-ext-q4','MTP · two-row kernel']]
const w=534/Math.max(...mtp.map(([k])=>p[k].stage.ms_per_output))
for(const [i,[c,label]] of [[blue,'Target model'],[amber,'Draft'],[gray,'Other']].entries()){
  bar(257+i*166,143,14,14,c); txt(279+i*166,156,label,15,c,600)
}
txt(899,156,'ms/token',16,gray,600,'end')
txt(1031,156,'Wins',16,gray,600,'end')
mtp.forEach(([k,n],i)=>{
  const y=203+i*72, r=p[k], a=r.stage, time=a.ms_per_output
  txt(40,y+6,n,17,navy,600)
  let x=257
  for(const [frac,c] of [[a.target,blue],[a.draft,amber],[a.rest+a.trim,gray]]){
    const v=time*frac/100,b=v*w
    bar(x,y-17,b,34,c)
    if(b>58) txt(x+b/2,y+6,v.toFixed(1),16,'white',600,'middle')
    x+=b
  }
  txt(899,y+6,time.toFixed(1),19,navy,600,'end')
  txt(1031,y+6,i?r.time.wins+' / 12':'base',18,gray,500,'end')
})
line(40,397,1040,397)
txt(40,435,'Both MTP runs accepted '+p['mtp1-small-q4'].accepted+' of '+p['mtp1-small-q4'].drafts+' drafts. Every answer matched ordinary decoding.',20,navy,700)
txt(40,473,'The target includes verification and any ordinary final step. Other includes sampling and exposed state work.',16,gray)
txt(40,501,'The native server overlaps some GPU and CPU work. The bars measure time at existing synchronization points.',16,gray)
txt(40,529,'Wins count complete requests faster than ordinary decoding. Each arm ran three rounds of four prompts.',16,gray)
finish('mtp')

const names={'stock-bf16':'Stock llama.cpp','native-bf16':'Our native build','max-bf16':'MAX · overlap','max-serial-bf16':'MAX · standard'}
const colors={'stock-bf16':navy,'native-bf16':green,'max-bf16':violet,'max-serial-bf16':amber}
const schedule=Object.entries(s.schedule)
const req=fs.readFileSync(d+'/requests.jsonl','utf8').trim().split('\n').map(JSON.parse)
const bfreq=req.filter(r=>r.experiment==='schedule')
const limit=Math.ceil(Math.max(...bfreq.map(x=>x.decode_tps)))
start('BF16 speed changed with run order','All servers used the same source weights. Each row shows four 32-token replies in one warm server session.',674)
const bx=v=>coords(v,0,limit,294,807)
for(let i=0;i<=5;i++) {
  const t=limit*i/5
  line(bx(t),170,bx(t),535)
  txt(bx(t),559,Number(t.toFixed(1)),14,gray,400,'middle')
}
txt(40,150,'Run order',15,gray,600)
txt(899,150,'tok/s',15,gray,600,'end')
txt(1034,150,'Total',15,gray,600,'end')
schedule.forEach(([k,r],i)=>{
  const arm=k.replace('-repeat',''),color=colors[arm],y=191+i*53
  txt(40,y+6,i+1,15,gray,600)
  txt(76,y+6,names[arm],18,color,600)
  line(bx(0),y,bx(r.tps),y,color,4)
  line(bx(r.tps),y-12,bx(r.tps),y+12,color,3)
  bfreq.filter(a=>a.arm===k).forEach((a,j)=>dot(bx(a.decode_tps),y+(j-1.5)*6,color,4.6))
  txt(899,y+6,r.tps.toFixed(2),18,color,700,'end')
  txt(1034,y+6,(r.ms/1000).toFixed(2)+' s',18,navy,500,'end')
})
line(40,580,1040,580)
txt(40,610,'Circles represent prompts. Lines show median generation speed. Total is median client time per request.',16,gray)
txt(40,639,'MAX rejected Q4_K. The two MAX modes ran in reverse order after the separate Q4 experiments.',16,gray)
finish('max')

if(s.holdout){
  const data=req.filter(x=>x.experiment==='holdout')
  const labels={garden:'Kitchen herbs',train:'Delayed train',baking:'Dense bread',scene:'Mystery opening'}
  const arms=['stock-q4','native-q4','joined-q4'], colors=[navy,green,violet]
  const max=Math.ceil(Math.max(...data.map(r=>r.ms))/1000)
  const scale=v=>coords(v,0,max*1000,244,814)
  start('Does combining the projections help chat?','Four held-out conversations, three rounds each. Seconds for a 48-token reply. Lower is faster.',735)
  for (const [i,label] of ['Stock llama.cpp','Our native build','Our combined projection'].entries()){
    const x=240+i*242
    dot(x,150,colors[i],6); txt(x+13,155,label,16,colors[i],600)
  }
  for(let j=0;j<=5;j++){
    const t=max*j/5
    line(scale(t*1000),180,scale(t*1000),620)
    txt(scale(t*1000),645,Number(t.toFixed(1))+' s',14,gray,400,'middle')
  }
  txt(1028,155,'Median',15,gray,600,'end')
  Object.entries(labels).forEach(([task,label],i)=>{
    const y=227+112*i
    txt(40,y+6,label,18,navy,600)
    arms.forEach((arm,k)=>{
      const list=data.filter(r=>r.arm===arm&&r.task===task).map(r=>r.ms).sort((a,b)=>a-b)
      const yy=y+(k-1)*27, c=colors[k]
      line(scale(list[0]),yy,scale(list[2]),yy,c,2)
      list.forEach((v,j)=>dot(scale(v),yy,c,j===1?7:4))
      txt(1028,yy+6,(list[1]/1000).toFixed(2)+' s',17,c,600,'end')
    })
  })
  line(40,666,1040,666)
  txt(40,700,'Combined projection won '+s['gate_vs_stock-q4'].wins+'/12 pairs against stock and '+s['gate_vs_native-q4'].wins+'/12 against our native build. Large dots mark medians.',17,navy,600)
  finish('holdout')
}

if(fs.existsSync(d+'/verify/summary.json')){
  const v=json('verify/summary')
  const strategies=[['separate','Separate token work'],['shared','Reuse packed bytes'],
    ['decoded','Reuse decoded weights'],['deferred','Sum at the end']]
  const limits=v.runs.flatMap(r=>strategies.flatMap(([k])=>[1,8].map(n=>
    100*(r.ratios[k+n+'_vs_stock'+n]-1))))
  const lo=Math.floor(Math.min(-5,...limits)/10)*10, hi=Math.ceil(Math.max(10,...limits)/10)*10
  const x=value=>coords(value,lo,hi,284,778)
  start('Two-token verification on the GPU','Time relative to stock Metal for one Q4_K gate, up and SwiGLU operation. Left of zero is faster.',643)
  for(const [i,c] of [navy,green].entries()){
    dot(275+i*203,149,c,6)
    txt(289+i*203,154,i?'Wait after eight':'Wait after each call',15,c,600)
  }
  txt(919,154,'Paired time',15,gray,600,'end')
  txt(1031,154,'Wins',15,gray,600,'end')
  for(let t=lo;t<=hi;t+=10){
    line(x(t),179,x(t),496,t===0?blue:light,t===0?2:1)
    txt(x(t),520,t+'%',13,t===0?blue:gray,500,'middle')
  }
  strategies.forEach(([key,name],i)=>{
    const y=216+80*i
    txt(40,y+5,name,17,navy,600)
    for(const n of [1,8]){
      const k=key+n+'_vs_stock'+n, a=v.pairs[k], c=n===1?navy:green
      const yy=y+(n===1?-13:13)
      const pos=v.runs.map(r=>x(100*(r.ratios[k]-1)))
      line(Math.min(...pos),yy,Math.max(...pos),yy,c,1.6)
      pos.forEach(p=>dot(p,yy,c,3.8))
      line(x(a.pct),yy-7,x(a.pct),yy+7,c,3)
      txt(919,yy+6,percent(a.pct),17,c,700,'end')
      txt(1031,yy+6,a.wins+' / 6',17,c,500,'end')
    }
  })
  line(40,543,1040,543)
  txt(40,576,'Each dot is one run of 40 matched sets. Vertical ticks show medians across six runs.',17,navy,600)
  txt(40,609,'Both token positions come from the same conversation. These timings cover one layer operation, excluding drafting.',16,gray)
  finish('verify')
}
