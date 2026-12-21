// Render directly from the paired trial. All latency axes start at zero.
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
const a=process.argv[2]?process.argv[2]+'/':'research/affine-mtp/',read=f=>readFileSync(a+f,'utf8'),s=JSON.parse(read('stats.json'))
const rows=read('chats.jsonl').trim().split('\n').map(JSON.parse)
const chats=JSON.parse(readFileSync('research/affine-mtp/sources.json','utf8')).list.map(({index})=>Object.fromEntries(['mtp','mlx','base'].map(arm=>
  [arm,rows.find(r=>r.index===index&&r.arm===arm)])))
const navy='#122843',slate='#48617b',muted='#72889d',ink='#14293d',teal='#007d71',blue='#4354bc',paper='#f5f7fa',line='#d7e0e9'
let out=''
const text=(x,y,t,size=22,c=ink,w=500,anchor='start')=>out+=`<text x="${x}" y="${y}" text-anchor="${anchor}" fill="${c}" font-size="${size}" font-weight="${w}">${t}</text>`
const rect=(x,y,w,h,c,r=0)=>out+=`<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${c}" rx="${r}"/>`
const dot=(x,y,r,c)=>out+=`<circle cx="${x}" cy="${y}" r="${r}" fill="${c}"/>`
const rule=(x,y,u,v,c=line,w=2)=>out+=`<path d="M${x} ${y}L${u} ${v}" stroke="${c}" stroke-width="${w}"/>`
function header(title,sub,height){
  out=`<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="${height}" viewBox="0 0 1400 ${height}" font-family="Helvetica Neue, Helvetica, sans-serif">`
  rect(0,0,1400,height,paper)
  text(56,52,'QWEN3.5-4B    /    MLX 4-BIT    /    APPLE M4',20,teal,700)
  text(1344,52,'30 CHATS     •     LOW POWER MODE',19,slate,600,'end')
  text(54,117,title,49,navy,700)
  text(56,161,sub,24,slate)
}
function save(name){
  writeFileSync(a+name+'.svg',out+'</svg>\n')
  execFileSync('rsvg-convert',[a+name+'.svg','-o',a+name+'.png'])
}
const pct=x=>(x>0?'+':'')+x.toFixed(1)+'%'
const labels=['Mojo + MTP','Mojo','Stock MLX-LM'],arms=['mtp','base','mlx'],colors=[teal,muted,blue]
header('Two-token verification on real chats','Median of 30 warm requests per engine. Same target weights, same prompts, one process at a time.',850)
for(const [j,[k,title,desc,format]] of [
  ['first_ms','First token','Lower is better',x=>Math.round(x)+' ms'],
  ['decode_tps','Decode','Higher is better',x=>x.toFixed(2)+' tok/s'],
  ['total_ms','Complete reply','Lower is better',x=>(x/1000).toFixed(2)+' s']
].entries()){
  const x=54+j*438,max=Math.max(...arms.map(arm=>s[arm][k]))
  rect(x,201,417,363,'white',16)
  text(x+24,248,title,30,navy,700)
  text(x+24,281,desc,20,slate)
  arms.forEach((arm,i)=>{
    const y=332+i*82,v=s[arm][k]
    text(x+24,y,labels[i],22,colors[i],700)
    text(x+392,y,format(v),24,navy,700,'end')
    rect(x+24,y+15,368,16,paper,5)
    rect(x+24,y+15,368*v/max,16,colors[i],5)
  })
}
rect(54,589,1293,174,navy,16)
text(80,633,'MTP vs stock MLX-LM',27,'white',700)
text(80,675,'Median paired change',21,'#b9cbe0')
text(80,710,'95% block bootstrap interval',19,'#b9cbe0')
for(const [j,[name,metric]] of [['First-token time saved','first'],['Decode speed gain','decode'],['Reply time saved','saved']].entries()){
  const x=427+j*306,r=s.mlx.vs[metric]
  text(x,631,name,21,'#cfe0f3',500)
  text(x,684,pct(r.median),37,'white',700)
  text(x,723,r.interval.map(pct).join(' to '),20,'#81e2ce',600)
}
text(55,812,'OpenAssistant  •  48-token cap  •  Greedy decoding  •  Startup and warmup excluded  •  Six blocks of five chats',21,slate)
save('summary')
header('MTP vs stock MLX-LM, chat by chat',`MTP finished first against stock MLX-LM on ${s.mlx.vs.saved.wins} of 30 chats. Each column is the same prompt in both engines.`,925)
rect(54,195,1292,646,'white',16)
const x=i=>155+i*39.2
const top=285,base=575,step=Math.max(1,Math.ceil(Math.max(...chats.flatMap(p=>[p.mtp.ms,p.mlx.ms]))/5000))
const y=v=>base-(base-top)*v/(step*5000)
text(86,245,'Complete reply · seconds',26,navy,700)
for(const [i,j] of [0,2].entries()){dot(938+168*i,237,8,colors[j]);text(956+168*i,245,labels[j],21,colors[j],700)}
for(let i=0;i<=5;i++){
  const v=i*step
  rule(131,y(v*1000),1318,y(v*1000),line,1.5)
  text(110,y(v*1000)+7,v,19,slate,500,'end')
}
text(86,638,'Draft acceptance',25,navy,700)
text(1314,638,`${s.draft.accepted} of ${s.draft.attempts} accepted   ·   ${s.draft.rate.toFixed(1)}%`,22,teal,700,'end')
for(let j=0;j<=2;j++){
  const h=774-53*j
  rule(131,h,1318,h,line,1.5)
  text(117,h+7,50*j+'%',18,slate,500,'end')
}
for(const [i,p] of chats.entries()){
  if(i&&i%5===0){
    const u=x(i)-19.6
    rule(u,274,u,576,line);rule(u,665,u,810,line)
  }
  const u=x(i),v=y(p.mtp.ms),w=y(p.mlx.ms),m=p.mtp.mtp,b=106*m.accepted/m.attempts
  rule(u-4,v,u+4,w,'#9caec2',2.5)
  dot(u+4,w,7.6,blue);dot(u-4,v,7.6,teal)
  rect(u-10,774-b,20,b,'#329f91',3)
  text(u,807,i+1,18,slate,500,'middle')
}
text(55,888,'Chat order follows the frozen prompt list. The engine order changes every five chats. Lower reply times are better.',21,slate)
save('pairs')
