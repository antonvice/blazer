// Render directly from immutable response and timing logs.
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const read=f=>JSON.parse(readFileSync(file(f+'.json'),'utf8'))
const s=read('stats'),d=read('analysis')
const ink='#142f46',muted='#506579',blue='#4b67b5',sea='#007865',red='#b24b2b',grid='#d5e0e8'
let svg
function txt(x,y,v,size=17,color=ink,anchor='start',weight=500){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" text-anchor="'+anchor+'" font-weight="'+weight+'">'+v+'</text>'
}
function ln(x,y,a,b,c=grid,w=1,dash=''){
  svg+='<path d="M'+x+','+y+' L'+a+','+b+'" stroke="'+c+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>'
}
function dot(x,y,c,size=5){
  svg+='<circle cx="'+x+'" cy="'+y+'" fill="'+c+'" r="'+size+'"/>'
}
function begin(label,title,sub,h){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'" viewBox="0 0 1200 '+h+'"><rect width="100%" height="100%" fill="#fafcfe"/><g font-family="Helvetica Neue,Arial,sans-serif">'
  txt(44,38,'M4   /   MIRAI QWEN3.5-4B-S   /   '+label,15,sea,'start',700)
  txt(44,83,title,34,ink,'start',700)
  txt(44,117,sub,18,muted)
}
function end(name){
  writeFileSync(file(name+'.svg'),svg+'</g></svg>\n')
  execFileSync('rsvg-convert',['-o',file(name+'.png'),file(name+'.svg')])
}
const pct=x=>(x>0?'+':'')+x.toFixed(1)+'%'
const old=s.priorVsUzu,lab=s.primary.vs_uzu.ms
begin('30 NEW CHATS','How often did we save 10% against Uzu?',
  'One pair per question. Early submission starts the GPU after layer one. Higher means less time waiting for the full reply.',694)
for(const [j,r] of [old,lab].entries()){
  const x=57+445*j,c=j?sea:blue
  dot(x,166,c,7)
  txt(x+15,172,(j?'One layer':'One buffer')+'   '+pct(r.paired)+' median    ·    '+r.wins+'/30 wins',18,c,'start',700)
}
txt(1150,172,'10% target',17,red,'end',700)
ln(1008,165,1048,165,red,2,'4,4')
const sorted=d.pairs.toSorted((a,b)=>a.cap-b.cap||a.lab-b.lab)
const span=sorted.flatMap(t=>[t.lab,t.prior])
const tick=Math.max(5,Math.ceil((Math.max(...span,10)-Math.min(...span,0))/35)*5)
const hi=Math.ceil(Math.max(...span,10)/tick)*tick,lo=Math.floor(Math.min(...span,0)/tick)*tick
const y=p=>210+323*(hi-p)/(hi-lo)
const x=i=>124+i*34.8
for(let p=lo;p<=hi;p+=tick){
  ln(99,y(p),1158,y(p),p===0?muted:grid,p===0?1.7:1)
  txt(85,y(p)+5,p+'%',15,muted,'end')
}
ln(99,y(10),1158,y(10),red,1.5,'6,5')
for(let k of [9.5,19.5])ln(x(k),204,x(k),547)
for(const [i,t] of sorted.entries()){
  ln(x(i)-3,y(t.prior),x(i)+3,y(t.lab),'#a5b4c3',2.5)
  dot(x(i)-3,y(t.prior),blue,5);dot(x(i)+3,y(t.lab),sea,5)
}
for(const [i,c] of [128,256,512].entries()){
  const a=s.byCap[c].vs_uzu.ms
  txt(x(4.5+i*10),572,c+' token cap',19,ink,'middle',700)
  txt(x(4.5+i*10),600,pct(a.paired)+' median    ·    '+a.wins+'/10 wins',17,sea,'middle',700)
}
ln(44,621,1155,621)
txt(44,653,'At least 10% saved on '+old.ten+'/30 with one buffer and '+lab.ten+'/30 with early submission.',20,ink,'start',700)
txt(44,679,'Each cap used different questions. Within each cap, dots are sorted by the early schedule’s time savings.',16,muted)
end('requests')

begin('UNCERTAINTY','Which gains held up across launches?',
  'Paired medians and 95% bootstrap intervals. The thick line resamples 12 launch blocks. The thin line resamples 30 questions.',726)
const groups=[
  ['One buffer vs Uzu',old],['One layer vs Uzu',lab],['One layer vs one buffer',s.primary.vs_prior.ms],
  ['First token vs Uzu',s.primary.vs_uzu.ttft],['Backend time vs Uzu',s.native.ms],['Backend decode rate vs Uzu',s.native.tps]
]
const size=Math.max(10,Math.ceil(Math.max(...groups.flatMap(([,r])=>[...r.ci95,...r.block95]).map(Math.abs))/10)*10)
const sx=v=>664+298*v/size
for(const v of [-size,-size/2,0,size/2,size]){
  ln(sx(v),191,sx(v),588,v?grid:muted,v?1:1.7)
  txt(sx(v),178,v+'%',15,muted,'middle')
}
txt(1080,178,'Median',15,muted,'end')
txt(1153,178,'Wins',15,muted,'end')
txt(43,178,'Complete HTTP requests',16,muted,'start',700)
txt(43,404,'Early submission, backend estimates',16,muted,'start',700)
for(const [i,[name,r]] of groups.entries()){
  const yy=i*58+221+(i>=3?50:0),c=i?sea:blue
  txt(43,yy+6,name,18,ink,'start',700)
  ln(sx(r.ci95[0]),yy-7,sx(r.ci95[1]),yy-7,c,1.5)
  ln(sx(r.block95[0]),yy+4,sx(r.block95[1]),yy+4,c,4)
  dot(sx(r.paired),yy+4,c,7)
  txt(1080,yy+6,pct(r.paired),18,c,'end',700);txt(1153,yy+6,r.wins+'/'+r.n,16,muted,'end')
}
ln(44,610,1155,610)
txt(44,645,'Right of zero is better. All rows show time saved except the last, which shows higher token throughput.',18,ink)
txt(44,675,'Server overhead affects HTTP times. Backend clocks differ, and Uzu logs rounded rates and time to first token.',17,muted)
txt(44,702,'The same M4 ran all 36 processes in sequence, with one warm-up per launch and no cross-request prefix reuse.',16,muted)
end('intervals')

begin('ENGINE COMPARISON','Where did the time go?',
 'One engine loaded at a time. Warm loopback requests through the last response byte, with separate one-token probes.',682)
const metrics=[
 ['HTTP request',a=>(a.ms/1000).toFixed(2)+' s'],
 ['First-token clock',a=>Math.round(a.ttft)+' ms'],
 ['One-token request',a=>Math.round(a.probe)+' ms'],
 ['Decode after first token',a=>a.tps.toFixed(2)+' tok/s'],
 ['Worker footprint',a=>(a.footprint/1e9).toFixed(2)+' GB']
]
for(const [i,[k,label,c]] of [['uzu','Uzu',ink],['prior','One buffer',blue],['lab','One layer',sea]].entries()){
  const x=365+i*270
  txt(x,171,label,20,c,'start',700)
  for(const [j,[title,format]] of metrics.entries()){
    const yy=210+j*72
    if(!i)txt(46,yy+7,title,19,ink,'start',600)
    const m=['ms','ttft','probe','tps','footprint'][j]
    const scale=200/Math.max(...['uzu','prior','lab'].map(key=>s.primary[key][m]))
    txt(x,yy+7,format(s.primary[k]),19,c,'start',700)
    ln(x,yy+26,x+200,yy+26,grid,9)
    ln(x,yy+26,x+scale*s.primary[k][m],yy+26,c,9)
  }
}
ln(44,568,1155,568)
txt(45,602,'Individual medians describe each worker. Performance comparisons use the paired changes on each question.',18,ink)
txt(45,632,'Decode uses response time after the backend’s first-token clock, so it includes server overhead. Higher is better for this row.',16,muted)
txt(45,657,'Memory is sampled after each request. These measurements exclude the lab HTTP adapter and do not measure peak usage.',16,muted)
end('engines')

begin('GPU SCHEDULING','Where did early submission save time?',
  'Time saved per returned token against the previous worker. Each dot is a question. The vertical mark is the median.',758)
const parts=[['outside','Outside GPU buffers'],['buffers','Inside GPU buffers'],['ms','Full HTTP request']]
const vals=k=>d.pairs.map(r=>r[k])
function axis(values,top,bottom){
  const max=Math.max(...values.map(Math.abs),0.1)
  const unit=10**Math.floor(Math.log10(max/2))
  const extent=2*Math.ceil(max/(2*unit))*unit
  const scale=v=>592+293*v/extent
  for(const val of [-extent,-extent/2,0,extent/2,extent]){
    ln(scale(val),top,scale(val),bottom,val?grid:muted,val?1:1.5)
    txt(scale(val),top-10,String(+val.toPrecision(3)),15,muted,'middle')
  }
  txt(1030,top-10,'Median',16,muted,'end')
  txt(1150,top-10,'Wins',16,muted,'end')
  return scale
}
function strip(f,y,points,label,m,wins,digits,suffix){
  txt(44,y+6,label,19,ink,'start',600)
  for(const [i,v] of points.toSorted((a,b)=>a-b).entries()){
    dot(f(v),y+(i%5-2)*7,v>0?sea:red,3.8)
  }
  ln(f(m),y-23,f(m),y+23,ink,3)
  txt(1030,y+6,(m>0?'+':'')+m.toFixed(digits)+suffix,18,ink,'end',700)
  txt(1150,y+6,wins,17,muted,'end')
}
txt(44,167,'30 NEW QUESTIONS   /   MILLISECONDS SAVED PER TOKEN',15,sea,'start',700)
const fx=axis(parts.flatMap(([k])=>vals(k)),211,398)
for(const [i,[k,label]] of parts.entries()){
  const a=d.cost[k]
  strip(fx,245+i*61,vals(k),label,a.median,a.wins+'/30',2,'')
}
txt(44,428,'Outside time includes CPU work, waits and the gap between GPU buffers. HTTP also includes the server adapter.',17,muted)
ln(44,453,1156,453)
txt(44,488,'SAME EXECUTABLE   /   PERCENT OF WORKER TIME SAVED AGAINST ONE BUFFER',15,sea,'start',700)
const gx=axis(d.development.flatMap(t=>t.blocks),534,664)
for(const a of d.development.slice(1)){
  strip(gx,508+a.after*61,a.blocks,'After layer '+a.after,a.saved,a.wins+'/36',2,'%')
}
txt(44,702,'Six familiar questions repeated in all six launch orders, capped at 32 tokens. Each dot is one launch block’s median.',17,muted)
txt(44,730,'Median and win counts on the right use all 36 paired requests. Right of zero means less elapsed time.',17,muted)
end('dispatch')

const ideal=d.optimistic
begin('SCHEDULING LIMITS','How many chats reached each target?',
  'Counts out of 30 at each threshold for total time saved against Uzu. Only the two solid lines are measured.',675)
const series=[
  ['One buffer',blue,d.pairs.map(t=>t.prior)],
  ['After layer 1',sea,d.pairs.map(t=>t.lab)],
  ['No worker time outside buffers (model)',red,ideal.frontier.map(t=>t.ceiling)]
]
const x0=v=>112+40*v,y0=v=>529-10.5*v
for(let t=0;t<=20;t+=2){
  ln(x0(t),207,x0(t),529,t===10?ink:grid,t===10?2:1)
  txt(x0(t),557,t+'%',16,t===10?ink:muted,'middle',t===10?700:500)
}
for(let n=0;n<=30;n+=5){
  ln(112,y0(n),915,y0(n));txt(94,y0(n)+5,n,16,muted,'end')
}
txt(44,188,'Chats',15,muted,'start',600)
txt(1053,213,'At least 10%',17,ink,'middle',700)
for(const [i,[title,color,samples]] of series.entries()){
  const a=[55,325,610][i],dash=i===2?'7,5':''
  ln(a,160,a+47,160,color,3,dash);txt(a+56,166,title,18,color,'start',700)
  let line=''
  for(let p=0;p<=20;p++){
    const n=samples.filter(v=>v>=p).length
    line+=(p?' L':'M')+x0(p)+','+y0(n)
    if(p===10){
      dot(x0(p),y0(n),color,5)
      txt(1053,280+i*88,n+'/30',27,color,'middle',700)
      txt(1053,305+i*88,['One buffer','After layer 1','Model'][i],16,muted,'middle')
    }
  }
  svg+='<path d="'+line+'" stroke="'+color+'" stroke-width="3" stroke-dasharray="'+dash+'" fill="none"/>'
}
ln(44,586,1156,586)
txt(44,620,'The model removes all worker time outside GPU buffers, including tokenization. GPU and HTTP adapter times stay fixed.',17,ink)
txt(44,650,'On a typical request, this removes '+ideal.outsideShare.toFixed(2)+'% of total time. The actual GPU buffer durations can change with the schedule.',17,muted)
end('targets')
