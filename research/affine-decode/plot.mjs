import {readFileSync,writeFileSync} from 'node:fs'
const file=f=>new URL(f,import.meta.url), read=f=>readFileSync(file(f),'utf8')
const s=JSON.parse(read('stats.json'))
const rows=read('chats.jsonl').trim().split('\n').map(JSON.parse).filter(t=>t.index!=null)
const ink='#173047',muted='#546b80',teal='#007666',purple='#674cb8'
let svg=''
function start(h){
  svg=`<svg xmlns="http://www.w3.org/2000/svg" width="1140" height="${h}" viewBox="0 0 1140 ${h}"><rect width="1140" height="${h}" fill="#f7f9fc"/><g font-family="Helvetica Neue, Arial, sans-serif">`
}
function text(x,y,str,size=16,weight=400,fill=ink,anchor='start'){
  svg+=`<text x="${x}" y="${y}" font-size="${size}" font-weight="${weight}" fill="${fill}" text-anchor="${anchor}">${str}</text>`
}
function bar(x,y,w,h,color){svg+=`<rect x="${x}" y="${y}" rx="3" width="${w}" height="${h}" fill="${color}"/>`}
function save(name){writeFileSync(file(name+'.svg'),svg+'</g></svg>\n')}
const signed=v=>(v>0?'+':'')+v.toFixed(1)+'%'
start(535)
text(42,50,'Where Qwen spends a decode step',31,700)
text(42,80,'Apple M4   /   Qwen3.5-4B MLX 4-bit   /   96 single-token steps   /   baseline worker',17,400,muted)
text(42,133,'GPU stages',21,700)
const names={up:'FFN gate + up',in:'Attention inputs',down:'FFN down',head:'Vocabulary',out:'Attention outputs',delta:'Recurrent update',attention:'Full attention'}
const p=s.profile, items=Object.keys(names).map(k=>[names[k],p[k].percent])
items.push(['All other stages',100-items.reduce((n,t)=>n+t[1],0)])
for(const [i,[name,pct]] of items.entries()){
  const y=170+i*37
  text(42,y,name,16,500);bar(210,y-15,pct*9.4,18,i<5?teal:'#8b9bb0')
  text(608,y,pct.toFixed(1)+'%',16,600,ink,'end')
}
text(670,133,'Gap between GPU steps',21,700)
for(const [i,[k,title]] of [['old','Original'],['fast','Fused kernels'],['overlap','Overlap'],['both','Combined']].entries()){
  const gap=s.calibration[k].gap,y=172+i*58
  text(670,y,title);text(1094,y,gap.toFixed(2)+' ms',16,600,ink,'end')
  bar(670,y+9,gap*245,15,i===3?teal:'#8b9bb0')
}
text(670,418,'A smaller gap helps only a fraction of each step.',16,600)
text(670,444,'Baseline GPU time was '+s.gpuStepMs.toFixed(1)+' ms per token.',16,400,muted)
text(42,502,'Stage shares use medians from split encoders. The gap test uses separate unsplit runs on the same prompts.',15,400,muted)
save('profile')
start(945)
text(42,50,'Decode on 18 multilingual chats',31,700)
text(42,80,'Apple M4   /   Qwen3.5-4B 4-bit   /   up to 48 output tokens   /   one warm worker at a time',17,400,muted)
for(const [i,[arm,title,color]] of [['old','Previous Mojo',ink],['new','Fused + overlap',teal],['mlx','Stock MLX-LM',purple]].entries()){
  const w=s.workers[arm],x=42+i*368
  text(x,130,title,18,600,color);text(x,173,w.rate.toFixed(2)+' tok/s',30,700,color)
  text(x,201,Math.round(w.first)+' ms to first token   ·   '+(w.ms/1000).toFixed(2)+' s total',15,400,muted)
}
text(42,260,'Decode speed change per chat',22,700)
text(1097,260,'Faster ↑',15,600,teal,'end')
const rate=t=>1000*(t.tokens.length-1)/(t.ms-t.first)
let values=rows.filter(t=>t.arm==='new').map(t=>[t,...['old','mlx'].map(arm=>{
  const other=rows.find(v=>v.arm===arm&&v.index===t.index)
  return t.tokens.length===other.tokens.length?100*(rate(t)/rate(other)-1):null
})])
const scale=136/Math.max(10,...values.flatMap(t=>t.slice(1).map(Math.abs)))
bar(42,290,13,13,teal);text(64,302,'vs previous Mojo',15)
bar(228,290,13,13,purple);text(250,302,'vs stock MLX-LM',15)
for(let tick of [-100,-75,-50,-25,-10,0,10,25,50,75,100])if(Math.abs(tick*scale)<153){
  const y=463-tick*scale
  bar(99,y,1000,1,tick?'#dce2e9':ink);text(86,y+5,tick+'%',14,400,muted,'end')
}
for(let [i,[t,a,b]] of values.entries()){
  const x=126+i*55.5
  for(const [j,v] of [a,b].entries())if(v!==null)
    bar(x-17+18*j,463-Math.max(v*scale,0),15,Math.abs(v*scale),j?purple:teal)
  text(x,636,t.lang,15,600,muted,'middle')
}
text(42,692,'Median paired decode gain and 95% bootstrap interval',21,700)
const tests=[['vs previous Mojo',s.paired.old.decodeGain,teal],['vs stock MLX-LM',s.paired.mlx.decodeGain,purple],
             ['vs previous, same process',s.sameProcess.decodeGain,teal]]
const unit=280/Math.max(...tests.flatMap(([,g])=>g.interval.map(Math.abs)))
bar(585,714,1,147,'#9aabb8')
for(const [i,[name,g,color]] of tests.entries()){
  const y=740+i*49,[lo,hi]=g.interval
  text(42,y+5,name,16,500)
  bar(585+lo*unit,y-2,(hi-lo)*unit,4,color)
  svg+=`<circle cx="${585+g.median*unit}" cy="${y}" r="8" fill="${color}"/>`
  text(1095,y+5,signed(g.median)+'  ['+signed(lo)+', '+signed(hi)+']',15,600,color,'end')
}
text(585,882,'0%',13,500,muted,'middle')
text(42,914,'The final row alternates complete requests inside one warmed process. Each test covers the same 18 prompts.',15,400,muted)
save('chats')
