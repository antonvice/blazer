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
  'Each line connects the two lab workers on one question. Higher means less time from HTTP send to complete reply.',694)
for(const [j,r] of [old,lab].entries()){
  const x=57+445*j,c=j?sea:blue
  dot(x,166,c,7)
  txt(x+15,172,(j?'Candidate':'Previous')+'   '+pct(r.paired)+' median    ·    '+r.wins+'/30 wins',18,c,'start',700)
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
txt(44,653,'At least 10% saved on '+old.ten+'/30 with the previous worker and '+lab.ten+'/30 with the candidate.',20,ink,'start',700)
txt(44,679,'Each cap used different questions. Within each cap, dots are sorted by the candidate’s time savings.',16,muted)
end('requests')

begin('UNCERTAINTY','Which gains held up across launches?',
  'Paired medians and 95% bootstrap intervals. The thick line resamples 12 launch blocks. The thin line resamples 30 questions.',726)
const groups=[
  ['Previous vs Uzu',old],['Candidate vs Uzu',lab],['Candidate vs previous',s.primary.vs_prior.ms],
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
txt(43,404,'Candidate backend estimates',16,muted,'start',700)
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
const a=read('screen-stats'),b=read('combine-stats')
begin('MEASURED CHANGES','Which changes survived complete requests?',
   'Six development prompts in two orders. Time saved against the unchanged worker. The 30 fresh questions are separate.',754)
const items=[
  ['Specialize vocabulary stride',a.m1],['Change gate/up arithmetic',a.m2],
  ['Wider unpack plus gate/up',a.m262],['Fuse residual with RMSNorm',a.m8],['Fuse residual into projection',a.m16],
  ['Submit two layers early',a.m32],['64-thread vocabulary groups',a.m512],
  ['Selected combination',b.m806],['Final trial vs previous', {request:s.primary.vs_prior.ms}]
]
const ex=Math.ceil(Math.max(...items.map(([,r])=>Math.abs(r.request.saved??r.request.paired)))/5)*5
const xp=v=>677+286*v/ex
for(let t of [-ex,-ex/2,0,ex/2,ex]){
  ln(xp(t),183,xp(t),647,t?grid:muted,t?1:1.6)
  txt(xp(t),168,t+'%',16,muted,'middle')
}
txt(45,168,'16-token calibration',16,muted,'start',700)
txt(1079,168,'Saved',16,muted,'end')
txt(1152,168,'Wins',16,muted,'end')
for(const [j,[label,r]] of items.entries()){
  const t=r.request,v=t.saved??t.paired,yy=210+48*j+(j>=7?44:0),c=j===8?blue:v>0?sea:red
  txt(45,yy+6,label,18,ink,'start',j>=7?700:500)
  ln(xp(0),yy,xp(v),yy,c,10)
  dot(xp(v),yy,c,5)
  txt(1079,yy+6,pct(v),18,c,'end',700)
  txt(1152,yy+6,t.wins+'/'+(r.n??t.n),17,muted,'end')
}
txt(45,545,'24-token selection and fresh trial',16,muted,'start',700)
ln(45,664,1155,664)
txt(45,699,'Median time outside GPU spans per output token in the fresh trial',18,muted)
txt(45,731,d.prior.outside.toFixed(2)+' ms previous     →     '+d.lab.outside.toFixed(2)+' ms candidate     ·     Lower on '+d.delta.outsideWins+' of 30 prompts',21,ink,'start',700)
end('experiments')

begin('ENGINE COMPARISON','Where did the time go?',
 'One engine loaded at a time. Warm loopback requests through the last response byte, with separate one-token probes.',682)
const metrics=[
 ['HTTP request',a=>(a.ms/1000).toFixed(2)+' s'],
 ['First-token clock',a=>Math.round(a.ttft)+' ms'],
 ['One-token request',a=>Math.round(a.probe)+' ms'],
 ['Decode after first token',a=>a.tps.toFixed(2)+' tok/s'],
 ['Worker footprint',a=>(a.footprint/1e9).toFixed(2)+' GB']
]
for(const [i,[k,label,c]] of [['uzu','Uzu',ink],['prior','Previous',blue],['lab','Candidate',sea]].entries()){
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

begin('DISPATCH DIAGNOSTIC','How early should the GPU start?',
  'Same weights and packed kernels throughout. Six prompts, five split positions and a second pass in reverse order.',676)
txt(46,178,'First submission',17,muted,'start',700)
txt(262,178,'Time outside GPU buffers¹',17,muted,'start',700)
txt(707,178,'Gap',16,muted,'end',700)
txt(860,178,'Step time',16,muted,'end',700)
txt(1004,178,'First pass',16,muted,'end',700)
txt(1150,178,'Reverse',16,muted,'end',700)
const limit=Math.max(...Object.values(d.cuts).map(g=>g.rest))
for(const [j,k] of [0,1,2,4,8].entries()){
  const row=d.cuts[k],yy=232+j*65,c=k===2?sea:blue
  txt(46,yy+5,k?'After '+k+(k===1?' layer':' layers'):'One buffer',18,ink,'start',650)
  ln(263,yy,492,yy,grid,13)
  ln(263,yy,263+229*row.rest/limit,yy,c,13)
  txt(588,yy+5,row.rest.toFixed(2)+' ms',16,c,'end',650)
  txt(707,yy+5,k?(1000*row.gap).toFixed(1)+' µs':'—',16,ink,'end')
  txt(860,yy+5,row.ms.toFixed(2)+' ms',16,ink,'end')
  txt(1004,yy+5,k?pct(row.paired):'Reference',17,c,'end',650)
  txt(1150,yy+5,k?pct(d.reverse[k].paired):'Reference',17,c,'end',650)
}
ln(46,530,1153,530)
txt(46,563,'¹ Step time minus the sum of both GPU buffer durations. The gap between buffers counts as outside time.',17,ink)
txt(46,596,'The first three columns are first-pass medians. Percentages compare identical token positions against one buffer.',16,muted)
txt(46,621,'The highlighted split was used in the main trial. The 186 token positions per pass are correlated within each question.',16,muted)
txt(46,653,'Warm development prompts only    /    No new holdout scores    /    No per-stage instrumentation',15,sea,'start',700)
end('dispatch')

