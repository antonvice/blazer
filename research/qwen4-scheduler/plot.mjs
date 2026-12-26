// Regenerate from the portable measurements using Node and librsvg.
import {readFileSync,existsSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const ink='#172A43',note='#52667F',gray='#7390A9',blue='#365ACA',teal='#007B70',rust='#AF482B',hair='#DFE7F0'
const load=f=>JSON.parse(readFileSync(f+'.json','utf8'))
const text=(x,y,s,size=20,color=ink,weight=500,end=false)=>svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+weight+'" text-anchor="'+(end?'end':'start')+'">'+s+'</text>'
const rect=(x,y,w,h,c,r=4)=>svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+c+'"/>'
let svg
function page(title,sub,height=920){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1440" height="'+height+'" font-family="Helvetica Neue, Arial, sans-serif">'
  rect(0,0,1440,height,'#F4F7FB',0)
  text(54,48,'BLAZER   /   EXPERT SCHEDULING',16,teal,700)
  text(1384,48,'QWEN4 35B A3B    •    UD-Q4_K_XL    /    APPLE M4 AIR    •    32 GiB',16,teal,700,true)
  text(54,110,title,43,ink,700)
  text(55,153,sub,22,note)
}
const save=name=>execFileSync('rsvg-convert',['-o',name+'.png'],{input:svg+'</svg>'})
const m=load('models')
page('Predicting the time saved by one cache hit','30,408 paired transfers on eight development chats. Six for training, one for validation, one for testing.')
rect(40,193,1360,532,'white',18)
text(72,247,'Upload time prediction error',29,ink,700)
text(72,282,'Lower is better. The dot plot uses a magnified scale in microseconds.',19,note)
const labels={mean:'Mean only',ngram:'Backoff n-gram',linear:'Linear',MLP:'MLP · deployed',SSM:'State space',spiking:'Spiking',graph:'Graph',transformer:'Transformer'}
for(const [i,x] of [410,430,450,470,490].entries()){
  rect(364+i*150,337,1.5,360,hair)
  text(348+i*150,325,x,16,note)
}
text(1170,325,'VALIDATION',16,blue,700,true)
text(1346,325,'TEST',16,teal,700,true)
for(const [i,[id,name]] of Object.entries(labels).entries()){
  const y=365+46*i, a=m.validation[id].rmse*1000, b=m.test[id].rmse*1000
  text(72,y,name,22,id==='MLP'?teal:ink,id==='MLP'?700:500)
  const pos=n=>364+(n-410)*7.5
  rect(pos(a),y-10,pos(b)-pos(a),4,hair)
  for (const [v,c,x] of [[a,blue,1170],[b,teal,1346]]){
    rect(pos(v)-8,y-16,16,16,c,8)
    text(x,y,v.toFixed(1),22,c,600,true)
  }
}
text(56,783,'The 81-parameter MLP won validation.',29,ink,700)
text(56,824,'The transformer led the separate test by 1.0 µs. One held-out conversation gives little evidence of a repeatable lead.',21,note)
text(56,881,'Target is the next avoided upload within 16 decode steps. RMSE uses signed differences clipped to ±2.5 ms. This excludes model compute.',18,note)
save('architectures')
if(!existsSync('summary.json')) process.exit()
const summary=load('summary')
const arms=[['stock','Stock llama.cpp',gray],['current','Current Blazer',blue],['scheduled','Blazer + MLP',teal]]
const change=summary.scheduled_vs_current
page('What changed across 30 unseen conversations?','One Qwen4 server at a time. Identical input IDs, 8 GiB expert cache and 128–512-token reply budgets.',1050)
function metric(x,y,k,title,unit,dp){
  rect(x,y,665,217,'white',15)
  text(x+25,y+41,title,23,ink,700)
  const values=arms.map(([e])=>summary.engines[e][k].median)
  arms.forEach(([,label,c],i)=>{
    const v=values[i],row=y+88+i*46
    text(x+25,row,label,20,note)
    rect(x+201,row-20,305*v/Math.max(...values),24,c)
    text(x+637,row,v.toFixed(dp)+' '+unit,21,ink,600,true)
  })
}
metric(42,191,'first_s','Time to first token  ↓','s',2)
metric(732,191,'decode_tps','Decode speed  ↑','tok/s',2)
metric(42,430,'total_s','Whole request  ↓','s',2)
metric(732,430,'footprint_GiB','Physical footprint  ↓','GiB',2)
metric(42,669,'rss_GiB','Peak resident set  ↓','GiB',2)
metric(732,669,'disk_GiB','Process disk reads  ↓','GiB',2)
const fmt=n=>(n>=0?'+':'')+n.toFixed(2)+'%'
text(48,948,'Scheduler vs current Blazer    '+fmt(change.request_speed.pct)+' paired request speed    •    '+change.request_speed.wins+'/30 wins',29,ink,700)
text(48,1001,'Bars show medians per chat, excluding startup and warm-up. Paired speed is the geometric mean of current time divided by scheduled time.',18,note)
save('comparison')
const data=readFileSync('requests.jsonl','utf8').trim().split('\n').map(JSON.parse)
const pairs=Array.from({length:30},(_,i)=>arms.map(([key])=>data.find(r=>r.index===i&&r.engine===key)))
page('Did the neural scheduler help each chat?','Current Blazer and scheduled Blazer use the same prompt policy. Each row is a separate pair of complete requests.',1450)
rect(40,187,1360,1095,'white',16)
const delta=p=>100*(p[1].ms/p[2].ms-1)
const max=Math.max(...pairs.map(p=>Math.abs(delta(p))),1)
for(const [x,s] of [[72,'CHAT'],[452,'INPUT'],[581,'CAP'],[950,'PAIRED SPEED'],[1207,'CURRENT'],[1360,'MLP']])text(x,234,s,16,note,700,x>100)
rect(860,254,2,1006,hair)
pairs.forEach((p,i)=>{
  const [_,a,b]=p,y=282+33*i,k=delta(p),w=190*Math.abs(k)/max,c=k>0?teal:rust
  if(i&&i%5===0)rect(68,y-23,1293,1,hair)
  text(72,y,a.label,19)
  text(452,y,a.input,18,note,500,true)
  text(581,y,a.cap,18,note,500,true)
  rect(k<0?860-w:862,y-15,w,16,c)
  text(k<0?850-w:872+w,y,fmt(k),17,c,600,k<0)
  text(1207,y,(a.ms/1000).toFixed(2)+' s',18,ink,500,true)
  text(1360,y,(b.ms/1000).toFixed(2)+' s',18,ink,500,true)
})
const [lo,hi]=change.request_speed.interval
text(56,1338,'Paired whole-request speed    '+fmt(change.request_speed.pct)+'    •    Block bootstrap interval    '+fmt(lo)+' to '+fmt(hi),27,ink,700)
text(56,1391,'Left is slower, right is faster. One pass in each configuration. The 95% interval resamples the six blocks of five chats.',19,note)
save('paired')

if (!existsSync('capacity.csv')) process.exit()
const budgets=new Map()
for (const line of readFileSync('capacity.csv','utf8').trim().split('\n').slice(1)) {
  const fields=line.split(','), mib=Number(fields[1])
  const [calls,hits,,bytes]=fields.slice(-5).map(Number)
  const total=budgets.get(mib)??{calls:0,hits:0,gib:0}
  total.calls+=calls
  total.hits+=hits
  total.gib+=bytes/2**30
  budgets.set(mib,total)
}
page('How much does expert memory buy us?', 'Replay of 30 chats   /   229,230 single-token layer checks per budget   /   Same routes and five Metal banks',690)
rect(40,190,1360,340,'white',18)
text(72,242,'Expert cache',23,ink,700)
text(308,242,'All eight experts resident',23,ink,700)
text(863,242,'Weights loaded on misses',23,ink,700)
for (const [i,[mib,t]] of [...budgets].entries()) {
  const y=304+i*60
  text(72,y,mib%1024 ? mib+' MiB' : mib/1024+' GiB',22,ink,600)
  rect(308,y-21,408,24,hair)
  rect(308,y-21,408*t.hits/t.calls,24,teal)
  text(802,y,(100*t.hits/t.calls).toFixed(1)+'%',22,ink,600,true)
  rect(863,y-21,360*t.gib/1024,24,blue)
  text(1360,y,t.gib.toFixed(1)+' GiB',22,ink,600,true)
}
text(54,586,'Doubling the cache from 4 to 8 GiB reduced simulated single-token weight transfers by 63%.',26,ink,700)
text(54,635,'Only 8 GiB was timed. Replay counts expert payload. Physical disk traffic and elapsed time can differ.',21,note)
save('capacity')
