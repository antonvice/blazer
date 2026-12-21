// Source files and raster previews stay together in the research archive.
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
const dir=process.argv[2]||'research/uzu-force'
const json=f=>JSON.parse(readFileSync(dir+'/'+f+'.json'))
const {packed,confirm,spans}=json('checks')
const ink='#142c42',muted='#486175',grid='#d7e1e8',lab='#006c67',uzu='#bd4c17',prior='#647393'
let svg
function rect(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function text(x,y,s,size=17,c=ink,bold=false,align='start'){
  svg+='<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+size+'" font-weight="'+(bold?700:400)+'" text-anchor="'+align+'">'+s+'</text>'
}
function page(h,title,sub){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'" font-family="Helvetica Neue,Arial,sans-serif">'
  rect(0,0,1200,h,'#fafcfd')
  text(40,40,'APPLE M4     /     MIRAI QWEN3.5-4B-S',16,lab,true)
  text(40,85,title,32,ink,true)
  text(40,119,sub,19,muted)
}
function save(name){
  const path=dir+'/'+name
  writeFileSync(path+'.svg',svg+'</svg>\n')
  execFileSync('rsvg-convert',['-w','1800',path+'.svg','-o',path+'.png'])
}
function bar(x,y,w,max,v,c,dec){
  const width=v*w/max
  rect(x,y-15,width,18,c)
  text(x+width+9,y,v.toFixed(dec),17,ink,true)
}
page(550,'Which changes survived calibration?','Separate experiments on known prompts. Bars show medians. Lower is better on both sides.')
text(40,172,'Decode  /  ms per token',23,ink,true)
text(631,172,'SME prefill  /  full request in ms',23,ink,true)
text(40,202,'3 prompts × 2 orders  ·  8 generated tokens')
text(631,202,'4 prompts × 2 orders  ·  24 generated tokens')
rect(599,155,1,346,grid)
const names=['Expanded','Packed before','Stream 2 rows','Stream 4 rows','Half 4 rows']
packed.forEach((r,i)=>{
  const y=249+45*i
  text(40,y,names[i])
  bar(190,y,310,Math.max(...packed.map(r=>r.decode)),r.decode,i===4?lab:prior,2)
})
confirm.forEach((r,i)=>{
  const y=249+45*i
  text(631,y,['GPU only','Split 25% CPU','Serial CPU'][i])
  bar(790,y,275,Math.max(...confirm.map(r=>r.ms)),r.ms,i?prior:lab,0)
  text(1155,y,i?r.wins+'/8':'base',16,muted,false,'end')
})
text(631,387,'Overlap on 32 profiled layers',18,ink,true)
const split=spans.find(r=>r.mode==='4608')
text(631,417,split.overlapMs.toFixed(1)+' of '+split.cpuMs.toFixed(1)+' ms of CPU work overlapped a GPU buffer.')
text(631,445,'The split won only '+confirm[1].wins+' of 8 paired requests against GPU only.')
rect(40,478,1120,1,grid)
text(40,513,'Time overlap is measured on a separate profiling pass. The held-out build uses four-row Mojo and GPU prefill.',18,muted)
save('kernels')
if(process.argv.includes('--checks'))process.exit()

const {primary:p,caps}=json('stats')
const colors={prior,lab,uzu},arms=Object.keys(colors)
const pct=n=>(n>0?'+':'')+n.toFixed(1)+'%'
page(735,'Warm requests on 30 new human questions','Each engine answered the same questions. Medians by output cap, with early stops included.')
arms.forEach((a,i)=>{
  const x=40+[0,280,564][i]
  rect(x,148,24,16,colors[a])
  text(x+36,163,['Previous engine','Packed Mojo','Stock Uzu 0.7.5'][i],18,ink,true)
})
const metrics=[['ttft',1,0,'First token  ·  ms ↓'],['tps',1,2,'Decode  ·  tokens/s ↑'],['ms',1000,2,'Full request  ·  s ↓']]
metrics.forEach(([key,scale,dec,label],i)=>{
  const x=148+348*i
  text(x,213,label,20,ink,true)
  const max=Math.max(...Object.values(caps).flatMap(s=>arms.map(a=>s[a][key]/scale)))
  Object.entries(caps).forEach(([cap,s],j)=>{
    const y=255+j*121
    if(i===0){
      text(40,y+22,cap,24,ink,true)
      text(40,y+46,'tokens',16,muted)
    }
    rect(x,y-20,1,80,grid)
    arms.forEach((a,k)=>bar(x,y+k*27,246,max,s[a][key]/scale,colors[a],dec))
  })
})
rect(40,587,1120,1,grid)
for(const [i,c] of [p.vs_prior,p.vs_uzu].entries()){
  const x=40+i*565
  text(x,628,'Time saved vs '+['previous','Uzu'][i]+'    '+pct(c.ms.pairedPct)+'    ·    '+c.ms.wins+'/30 wins',22,ink,true)
  text(x,659,'95% bootstrap interval    '+c.ms.ci95.map(pct).join('  to  '),18,muted)
}
text(40,706,'Positive savings favor packed Mojo. First token uses backend time. Full requests include local HTTP overhead.',17,muted)
save('overview')

const raw=readFileSync(dir+'/chats.jsonl','utf8').trim().split('\n').map(JSON.parse)
const items=json('sources').list.filter(t=>!t.spare).map(t=>{
  const a=Object.fromEntries(raw.filter(r=>r.index===t.index).map(r=>[r.arm,r]))
  const saved=k=>100*(1-a.lab.ms/a[k].ms)
  return {...t,a,prior:saved('prior'),uzu:saved('uzu')}
})
page(960,'Every question counts','Complete request time saved by packed Mojo. Right of zero is faster. Each row is one question in trial order.')
const max=Math.ceil(Math.max(...items.flatMap(r=>[Math.abs(r.prior),Math.abs(r.uzu)]))/10)*10
text(40,169,'ID',16,muted,true)
text(126,169,'Cap',16,muted,true)
text(960,169,'Output tokens  P / M / U',16,muted,true)
for(const [x,label] of [[390,'vs previous'],[760,'vs Uzu']]){
  for(const sign of [-1,1])text(x+sign*150,169,pct(sign*max),15,muted,false,'middle')
  text(x,169,label,17,ink,true,'middle')
  rect(x,183,1,683,muted)
}
items.forEach((r,i)=>{
  const y=202+22.5*i
  text(40,y,r.index+'  '+r.lang,15,ink)
  text(126,y,r.cap,15,muted)
  for(const [x,k] of [[390,'prior'],[760,'uzu']]){
    const w=r[k]*150/max
    rect(x+Math.min(0,w),y-10,Math.abs(w),11,w>0?lab:uzu)
  }
  text(960,y,arms.map(a=>r.a[a].n).join(' / ')+(r.a.uzu.sha===r.a.lab.sha?'':'  *'),16)
})
rect(40,881,1120,1,grid)
text(40,912,'P = previous     M = packed Mojo     U = Uzu     * = different reply bytes between packed Mojo and Uzu',17,muted)
text(40,938,'Counts use each engine’s reporting convention. A stop token can add one to the Uzu count.',16,muted)
save('pairs')
