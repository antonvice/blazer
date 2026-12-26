// Regenerate both charts from the verified per-request measurements.
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const rows=readFileSync('runs.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(r=>r.label!=='Warmup')
const chats=JSON.parse(readFileSync('chats.json')).map(x=>x[0])
const pick=(e,set)=>rows.filter(r=>r.engine===e&&(!set||r.set===set))
const med=a=>{const b=[...a].sort((x,y)=>x-y);return (b[b.length/2-1]+b[b.length/2])/2}
const sum=a=>a.reduce((a,b)=>a+b,0)
const ink='#112e40',muted='#4d6371',line='#d6e0e3',light='#f2f6f7',blazer='#007f77',stock='#515999',waste='#c15426'
const GiB=2**30,MiB=2**20
let svg=''
function rect(x,y,w,h,fill,r=0){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+fill+'"/>'}
function txt(x,y,t,size=21,fill=ink,weight=400,anchor='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+fill+'" font-weight="'+weight+'" text-anchor="'+anchor+'">'+t+'</text>'
}
function header(title){
  svg=''
  rect(0,0,1600,154,ink)
  txt(50,43,'BLAZER    /    M4 MACBOOK AIR    +    32 GiB UNIFIED MEMORY',21,'#95e1d0',700)
  txt(50,101,title,46,'white',700)
  txt(50,135,'Qwen4-35B-A3B Heretic v3   ·   UD-Q4_K_XL   ·   36.24 GB across two shards   ·   6 GiB expert cache   ·   24 tokens per response',21,'#d6e1e6')
}
function key(x,y,color,text){rect(x,y-16,18,18,color,4);txt(x+29,y,text,20,ink,700)}
function save(name,h){
  const data='<svg xmlns="http://www.w3.org/2000/svg" width="1600" height="'+h+'" font-family="Helvetica Neue, Arial, sans-serif"><rect width="100%" height="100%" fill="white"/>'+svg+'</svg>'
  execFileSync('rsvg-convert',['-o',name+'.png'],{input:data})
}
const metrics=[
  ['First token','seconds  /  lower',x=>x.ttft/1000],
  ['Decode speed','tokens/s  /  higher',x=>x.tps],
  ['Resident memory','peak GiB  /  lower',x=>x.peakRSS/GiB],
  ['Physical footprint','peak GiB  /  lower',x=>x.peakFoot/GiB]]
header('First token, decode and memory on the same eight chats')
key(50,201,blazer,'Blazer · SSD streaming')
key(365,201,stock,'llama.cpp · mapped experts')
txt(1548,201,'The large numbers are medians for the four held-out chats.',21,muted,400,'end')
for(const [i,name] of chats.entries()){
  const y=431+80*i+(i>=4?54:0)
  if(i%2===0)rect(37,y-36,1526,76,light,8)
  txt(53,y-2,name,23,ink,700)
  txt(53,y+24,pick('blazer').find(x=>x.label===name).input+' input tokens',18,muted)
}
txt(52,379,'DEVELOPMENT    /    Used to choose the prediction threshold',19,muted,700)
txt(52,753,'HOLDOUT    /    Threshold fixed before these chats',19,muted,700)
for(const [j,[title,unit,f]] of metrics.entries()){
  const x=224+j*338, scale=225/Math.max(...rows.filter(x=>['blazer','stock'].includes(x.engine)).map(f))
  txt(x,252,title,27,ink,700)
  txt(x,279,unit,19,muted)
  for(const [i,engine] of ['blazer','stock'].entries()){
    const color=i?stock:blazer, data=pick(engine)
    txt(x+145*i,328,med(pick(engine,'holdout').map(f)).toFixed(2),38,color,700)
    for(const [k,name] of chats.entries()){
      const v=f(data.find(x=>x.label===name)), y=431+80*k+(k>=4?54:0)+i*27-13
      rect(x,y-8,scale*v,16,color,4)
      txt(x+236,y+7,v.toFixed(2),20,color,700)
    }
  }
}
rect(40,1101,1520,2,line)
txt(52,1139,'Each bar starts at zero. Timings use streamed token IDs after warm-up. The two servers ran separately on identical prompt IDs.',21,muted)
txt(52,1174,'Resident memory includes mapped pages. Physical footprint is a separate macOS measure. Peaks were sampled every 25 ms.',21,muted)
txt(52,1207,'Reference build 13146 · Unsloth llama.cpp 963971fd8 · Metal · batch one · 512-token context · no prompt reuse',19,muted)
save('chats',1238)
function reads(data){
  const used=sum(data.map(x=>x.pred.used_bytes))/MiB, requested=sum(data.map(x=>x.pred.guessed_bytes))/MiB
  return {used,wasted:requested-used,requested,precision:requested?100*used/requested:0}
}
for(const set of ['development','holdout',undefined])for(const e of ['stock','previous','blazer','pilot']){
  const a=pick(e,set)
  if(!a.length)continue
  console.log(set??'all',e,...[...metrics.map(m=>m[2]),x=>x.ms/1000,x=>x.diskBytes/GiB,x=>x.loadMs/1000].map(f=>med(a.map(f)).toFixed(3)),
              ...(e==='stock'?[]:Object.values(reads(a)).map(v=>v.toFixed(2))))
}
header('How much speculative reading paid off?')
key(50,208,blazer,'Used after routing')
key(330,208,waste,'Discarded')
txt(1545,208,'Predicted payload, summed across four requests per group',21,muted,400,'end')
const pairs=['development','holdout'].flatMap(set=>['previous','blazer'].map(e=>reads(pick(e,set))))
const scale=690/Math.max(...pairs.map(x=>x.requested))
for(const [i,d] of pairs.entries()){
  const y=335+95*i+(i>=2?105:0)
  if(i%2===0){
    rect(40,y-83,1520,51,light,6)
    txt(56,y-49,i?'HOLDOUT':'DEVELOPMENT',20,muted,700)
    for(const [x,s] of [[1050,'Used'],[1210,'Wasted'],[1380,'Useful share']])txt(x,y-49,s,20,muted,700)
  }
  txt(54,y+14,i%2?'New predictor':'Previous predictor',23,ink,700)
  rect(309,y-12,d.used*scale,34,blazer)
  rect(309+d.used*scale,y-12,d.wasted*scale,34,waste)
  txt(1050,y+14,d.used.toFixed(1)+' MiB',22,blazer,700)
  txt(1210,y+14,d.wasted.toFixed(1)+' MiB',22,waste,700)
  txt(1380,y+14,d.precision.toFixed(1)+'%',24,ink,700)
}
rect(40,793,1520,2,line)
txt(51,837,'Total disk reads reported by macOS',30,ink,700)
txt(51,873,'Median per held-out request, including on-demand reads, mapped pages and speculation',21,muted)
const disks=['stock','previous','blazer'].map(e=>med(pick(e,'holdout').map(r=>r.diskBytes/GiB)))
for(const [i,v] of disks.entries()){
  const width=950*v/Math.max(...disks),y=914+i*53
  txt(52,y+17,['llama.cpp','Previous Blazer','Blazer'][i],22,ink,700)
  rect(309,y,width,19,[stock,'#5c8390',blazer][i],4)
  txt(325+width,y+17,v.toFixed(2)+' GiB',22,ink,700)
}
txt(51,1097,'Speculative payload excludes alignment and mandatory expert reads. Process I/O counters do not measure physical NAND traffic.',21,muted)
save('reads',1134)
