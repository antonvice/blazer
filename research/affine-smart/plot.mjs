import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
const a=process.argv[2]?process.argv[2]+'/':'research/affine-smart/'
const read=f=>readFileSync(a+f,'utf8')
const s=JSON.parse(read('stats.json')),m=s.main
const late=s.manifest!==JSON.parse(readFileSync('research/affine-smart/sources.json','utf8')).sha256
const pairs=[...Map.groupBy(read('chats.jsonl').trim().split('\n').map(JSON.parse),r=>r.index).values()]
  .map(v=>Object.fromEntries(v.map(t=>[t.arm,t]))).filter(p=>s.selected.includes(p.mlx.index))
const navy='#112b46',muted='#4c647c',teal='#007769',blue='#4756c1',rust='#ac481b',gray='#d7e1eb',paper='#f4f7fa'
const rate=t=>1000*(t.tokens.length-1)/(t.ms-t.first),pc=n=>(n>0?'+':'')+n.toFixed(1)+'%'
let svg
const text=(x,y,t,z=22,c=navy,w=500,anchor='start')=>svg+=`<text x="${x}" y="${y}" font-size="${z}" fill="${c}" font-weight="${w}" text-anchor="${anchor}">${t}</text>`
const line=(x,y,u,v,c=gray,w=2)=>svg+=`<path d="M${x},${y} L${u},${v}" stroke="${c}" stroke-width="${w}"/>`
const rect=(x,y,w,h,c,r=0)=>svg+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" rx="${r}"/>`
const dot=(x,y,r,c)=>svg+=`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`
function start(title,subtitle,h,group='30 CHATS'){
  svg=`<svg width="1400" height="${h}" viewBox="0 0 1400 ${h}" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica Neue, Helvetica, sans-serif">`
  rect(0,0,1400,h,paper)
  text(55,49,'QWEN3.5-4B    /    MLX 4-BIT    /    M4',20,teal,700)
  text(1345,49,group+'    •    LOW POWER MODE',19,muted,600,'end')
  text(53,116,title,47,navy,700)
  text(55,163,subtitle,23,muted)
}
function save(name){
  writeFileSync(a+name+'.svg',svg+'</svg>\n')
  execFileSync('rsvg-convert',[a+name+'.svg','-o',a+name+'.png'])
}
start(late?'Delayed MTP calibration vs stock MLX-LM':'Adaptive MTP vs stock MLX-LM','Median decode speed in tokens per second. Each group has 10 matched prompts with at least 128 output tokens.',865)
const top=Math.max(...s.caps.flatMap(t=>[t.mlx.tps,t.adaptive.tps]))
for(const [i,t] of s.caps.entries()){
  const x=54+i*438
  rect(x,207,416,340,'white',15)
  text(x+25,255,t.limit+'-token cap',31,navy,700)
  for(const [j,[arm,label,color]] of [['adaptive','Mojo + adaptive MTP',teal],['mlx','Stock MLX-LM',blue]].entries()){
    const y=313+j*83,v=t[arm].tps
    text(x+26,y,label,22,color,600);text(x+390,y,v.toFixed(2),26,navy,700,'end')
    rect(x+26,y+15,362,17,paper,5);rect(x+26,y+15,362*v/top,17,color,5)
  }
  line(x+26,460,x+390,460)
  text(x+26,502,pc(t.decode.median)+' paired',23,t.decode.median>=0?teal:rust,700)
  text(x+390,502,t.decode.wins+'/10 wins',22,muted,600,'end')
}
rect(54,574,1292,184,navy,16)
for(const [i,[k,v,n]] of [
  ['Decode gain',pc(m.decode.median),'Median per prompt'],
  ['Decode wins',m.decode.wins+'/30',m.decode.over10+' at least 10% faster'],
  ['First token',Math.round(m.adaptive.first)+' ms','Stock '+Math.round(m.mlx.first)+' ms'],
  ['Draft hits',m.acceptance.toFixed(1)+'%',m.shutdown+' shutdowns']
].entries()){
  const x=88+i*318
  text(x,623,k,22,'#c5d6eb',600);text(x,681,v,42,'white',700);text(x,722,n,20,'#92e3d2',600)
}
text(55,813,'95% block bootstrap interval for paired decode gain    '+m.decode.interval.map(pc).join(' to '),22,muted)
text(1341,813,'One test worker at a time',21,muted,500,'end')
save('throughput')

start('Every chat, in benchmark order','The dots compare speeds on the same prompt. The bars mark the output token where speculation stopped.',924)
rect(54,204,1292,631,'white',16)
text(86,255,'Tokens per second',26,navy,700)
dot(795,247,8,teal);text(813,255,'Mojo + adaptive MTP',21,teal,700)
dot(1094,247,8,blue);text(1112,255,'Stock MLX-LM',21,blue,700)
const x=i=>155+i*39.2,rates=pairs.flatMap(p=>[rate(p.adaptive),rate(p.mlx)])
const low=Math.max(0,Math.floor(Math.min(...rates))-1),step=Math.ceil((Math.max(...rates)-low+0.5)/5)
const y=v=>574-(v-low)/(step*5)*280
for(let j=0;j<=5;j++){
  line(128,y(low+j*step),1318,y(low+j*step),gray,1.5)
  text(113,y(low+j*step)+7,low+j*step,19,muted,500,'end')
}
text(86,631,'Token at MTP shutdown',24,navy,700)
text(1312,631,m.shutdown+' of 30 switched to ordinary decode',20,rust,600,'end')
const last=10*Math.ceil(Math.max(2,...pairs.map(p=>p.adaptive.mtp.stop_after))/10)
for(let j=0;j<=2;j++){
  line(128,760-50*j,1318,760-50*j,gray,1.5)
  text(116,767-50*j,last*j/2,18,muted,500,'end')
}
for(const [i,{adaptive:t,mlx:b}] of pairs.entries()){
  const u=x(i),v=y(rate(t)),w=y(rate(b)),stop=t.mtp.stop_after
  const h=100*stop/last
  line(u-5,v,u+5,w,'#a7bacb',2.5);dot(u-5,v,7.4,teal);dot(u+5,w,7.4,blue)
  if(stop)rect(u-10,760-h,20,h,rust,3)
  else text(u,746,'on',16,teal,600,'middle')
  text(u,799,i+1,18,muted,500,'middle')
}
text(55,887,late?'After 16 verification passes, three ordinary steps set the cost estimate. A green “on” means speculation stayed on.':'The first three ordinary steps set the cost estimate. Shutdown lasts until the end of that reply.',21,muted)
save('chats')
if(s.probes){
  start('Where did the GPU save time?','Separate GPU microbenchmarks on the same weights. Each comparison alternates the order across 20 pairs.',714,'KERNEL TIMING')
  for(const [i,[key,label]] of [['state','24 recurrent layers'],['vocab','Compact draft head'],['extended','Extended draft head']].entries()){
    const x=54+i*438,t=s.probes[key],top=Math.max(t.prior,t.current)
    rect(x,205,416,360,'white',16)
    text(x+22,256,label,28,navy,700)
    text(x+22,294,i?t.count.toLocaleString('en-US')+' of 248,320 rows':'Two verification rows',20,muted)
    for(const [j,[k,word,c]] of [['prior','Previous',blue],['current','New',teal]].entries()){
      const v=t[k],y=348+j*76
      text(x+24,y,word,22,c,600);text(x+390,y,v.toFixed(3)+' ms',23,navy,600,'end')
      rect(x+24,y+14,364*v/top,16,c,4)
    }
    text(x+24,519,pc(t.saved.median)+' time saved',23,t.saved.median>=0?teal:rust,700)
  }
  text(55,619,'Bars show median Metal command time. Percentages use matched pairs. Positive values indicate time saved.',21,muted)
  text(55,662,'Deterministic activations, isolated kernels. Complete chat measurements are shown separately.',21,muted)
  save('operators')
}
