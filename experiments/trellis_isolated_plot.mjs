import assert from 'node:assert/strict'
import {median} from './step_stats.mjs'
import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
const dir=process.argv[2]||'research/uzu-packed'
const read=f=>readFileSync(dir+'/'+f,'utf8')
const s=JSON.parse(read('stats.json')),p=s.primary
const questions=JSON.parse(read('sources.json')).list.filter(t=>!t.spare)
const raw=read('chats.jsonl').trim().split('\n').map(JSON.parse)
const arms=['prior','lab','uzu']
const {suite}=JSON.parse(read('config.json')),decode=suite==='decode',ffn=decode||suite==='ffn'
const names=decode?['Prior fused','Eight-row Mojo','Stock Uzu']:ffn?['Prior packed','Fused Mojo','Stock Uzu']:['Previous','Packed Mojo','Stock Uzu']
const colors=['#697990','#006e6b','#b6521b']
const ink='#14283e',note='#506479',rule='#d2dde7',light='#eef3f8',green=colors[1],orange=colors[2]
const pairs=questions.map(t=>{
  const byArm=a=>arms.map(k=>a.find(r=>r.index===t.index&&r.arm===k))
  const a=byArm(raw)
  return {...t,a,prior:100*(1-a[1].ms/a[0].ms),uzu:100*(1-a[1].ms/a[2].ms)}
})
let svg
function rect(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>'}
function circle(x,y,r,c){svg+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
function text(x,y,label,size=18,c=ink,bold=false,align='start'){
  svg+='<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+size+'" font-weight="'+(bold?700:400)+'" text-anchor="'+align+'">'+label+'</text>'
}
function page(h,title,subtitle){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="'+h+'" font-family="Helvetica Neue,Arial,sans-serif">'
  rect(0,0,1280,h,'#fbfcfe')
  text(40,39,'MIRAI QWEN3.5-4B-S    /    APPLE M4    /    32 GiB',16,green,true)
  text(1240,39,'ONE ENGINE LOADED AT A TIME',15,note,true,'end')
  text(40,85,title,33,ink,true)
  text(40,118,subtitle,18,note)
}
function save(name){
  const f=dir+'/'+name
  writeFileSync(f+'.svg',svg+'</svg>\n')
  execFileSync('rsvg-convert',['-w','1920',f+'.svg','-o',f+'.png'])
}
function key(y){
  arms.forEach((a,i)=>{
    const x=40+i*210
    rect(x,y-14,22,15,colors[i])
    text(x+32,y,names[i],18,ink,true)
  })
}
const pct=n=>(n>0?'+':'')+n.toFixed(Math.abs(n)<.05?2:1)+'%'
function bars(x,y,w,label,values,dec=2){
  text(x,y,label,20,ink,true)
  const top=Math.max(...values)
  values.forEach((v,i)=>{
    const width=(w-90)*v/top
    rect(x,y+20+i*30,width,18,colors[i])
    text(x+width+8,y+35+i*30,v.toFixed(dec),17,ink,true)
  })
}
page(794,'What changed on 30 fresh chats?','Medians over 30 questions, including early stops. Each engine answered the same 10 questions per output cap.')
key(165)
const metrics=[['ttft','First token · ms ↓',1,0],['probe','One-token HTTP · ms ↓',1,0],['tps','Est. decode · tok/s ↑',1,2],['ms','Full request · s ↓',1000,2]]
metrics.forEach(([k,label,scale,dec],i)=>bars(40+i*306,215,292,label,arms.map(a=>p[a][k]/scale),dec))
rect(40,352,1200,1,rule)
text(40,392,'Paired change for '+names[1],24,ink,true)
text(40,425,'Each dot is the median across questions. Lines show 95% bootstrap intervals. Positive values favor '+names[1]+'.',18,note)
const all=metrics.flatMap(([k])=>[p.vs_prior[k],p.vs_uzu[k]])
const max=Math.max(10,Math.ceil(Math.max(...all.flatMap(r=>r.ci95.map(Math.abs)))/10)*10)
for(const [j,arm] of ['prior','uzu'].entries()){
  const x=270+j*500,center=x+150
  text(x,474,j?'vs stock Uzu':'vs previous engine',20,ink,true)
  text(x+455,474,'Wins',17,note,true,'end')
  for(const d of [-1,0,1]){
    const px=center+d*150
    rect(px,515,1,196,d===0?note:rule)
    text(px,504,d*max+'%',15,note,false,'middle')
  }
  metrics.forEach(([k,label],i)=>{
    const y=541+49*i,r=p['vs_'+arm][k],v=r.paired,c=v>0?green:orange
    if(!j)text(40,y+5,label.split(' ·')[0],18,ink,true)
    const [lo,hi]=r.ci95.map(t=>center+t*150/max)
    rect(lo,y-2,hi-lo,4,c)
    for(const a of [lo,hi])rect(a,y-6,2,12,c)
    circle(center+v*150/max,y,7,c)
    text(x+390,y+6,pct(v),17,c,true,'end')
    text(x+455,y+6,r.wins+'/'+r.n,17,ink,false,'end')
  })
}
text(40,757,'First token uses backend clocks. One-token HTTP is separate. Estimated decode includes time through HTTP completion.',17,note)
save('overview')

if(ffn){
  const {ffnPlots}=await import('./trellis_ffn_plot.mjs')
  ffnPlots({page,save,text,rect,circle,read,s,p,pairs,colors,ink,note,light,rule,green,orange,pct,decode})
  if(decode){
    const {decodePlots}=await import('./trellis_decode_plot.mjs')
    decodePlots({page,save,text,rect,circle,read,s,p,pairs,colors,ink,note,light,rule,green,orange,pct,bars,key})
  }
}else{
page(839,'Where does the time go?','Process memory after a response, launch through an 8-token answer, then a separate GPU profile on known prompts.')
key(165)
bars(40,214,382,'Physical footprint · GB',arms.map(k=>p[k].footprint/1e9))
bars(450,214,382,'Resident size · GB',arms.map(k=>p[k].rss/1e9))
bars(855,214,382,'Launch + warm-up · s',arms.map(k=>s.launch[k].throughWarm/1000))
text(40,368,'Footprint and resident size count file-backed memory differently. The model file can stay mapped in both cases.',17,note)
rect(40,392,1200,1,rule)
text(40,436,'Prefill GPU stages for 24 input tokens',24,ink,true)
text(40,468,'Sum of median stage durations in milliseconds. Diagnostic encoders add overhead. Each row is a separate run.',17,note)
const ops=['up','down','in','out','head','rotateQ','delta','other']
const groups=['expanded-stages','lean-stages','wide-compare','rot-stages']
const matrix=groups.map(g=>s.stages[g][24])
const totals=matrix.map(row=>ops.reduce((a,k)=>a+row[k],0))
const labels=['Gate/up','Down','Mixer in','Mixer out','Head','Rotate','State','Other']
labels.forEach((label,i)=>text(340+103*i,516,label,16,note,true,'middle'))
text(1180,516,'Total',16,ink,true,'middle')
matrix.forEach((row,j)=>{
  const y=533+j*54
  text(40,y+27,['Expanded baseline','First packed kernel','Wider tiles','Wider + rotation'][j],18,ink,true)
  for(const [i,k] of ops.entries()){
    const x=340+103*i
    rect(x-49,y,98,42,light)
    rect(x-49,y+36,98*row[k]/Math.max(...matrix.map(r=>r[k])),6,j===3?green:colors[0])
    text(x,y+25,row[k].toFixed(1),17,ink,false,'middle')
  }
  text(1180,y+27,totals[j].toFixed(1),18,ink,true,'middle')
})
text(40,799,'Each small bar is scaled within its column. The profile isolates operations and does not measure hardware bandwidth.',17,note)
save('stages')

page(782,'Where would the next speedup matter?','Top panel uses the 30 complete packed requests. Bottom panel uses a separate GPU profile with encoder timestamps.')
const share=s.budget.lab.share
text(40,172,'Fraction of total packed request time',22,ink,true)
rect(40,196,12*share,38,orange)
rect(40+12*share,196,1200-12*share,38,green)
text(40,266,'Through first token   '+share.toFixed(1)+'%',18,orange,true)
text(1240,266,'Remaining work   '+(100-share).toFixed(1)+'%',18,green,true,'end')
text(40,310,'The median request spent '+s.outsideGpuPct.toFixed(1)+'% of wall time outside GPU command-buffer intervals, including client and host work.',18,note)
rect(40,346,1200,1,rule)
text(40,388,'Share of profiled stage time',22,ink,true)
const breakdown=[['Feed-forward',v=>v.up+v.down],['Mixer projections',v=>v.in+v.out],['Vocabulary head',v=>v.head],['Rotate + quantize',v=>v.rotateQ],['Recurrent state',v=>v.delta],['Other',v=>v.other]]
for(const [j,n] of [24,1].entries()){
  const x=315+j*476,color=j?green:colors[0]
  const stages=s.stages['rot-stages'][n],total=ops.reduce((a,k)=>a+stages[k],0)
  text(x,431,j?'Decode · 1 token':'Prefill · 24 tokens',18,ink,true)
  for(const [i,[label,get]] of breakdown.entries()){
    const y=464+i*40,v=100*get(stages)/total
    if(!j)text(40,y+6,label,18,ink)
    rect(x,y-10,338,20,light)
    rect(x,y-10,v*338/60,20,color)
    text(x+352,y+6,v.toFixed(1)+'%',17,color,true)
  }
}
text(40,738,'Each bar uses a 0–60% scale. Command-buffer intervals can include stalls. Stage shares are ratios of median timings.',17,note)
save('budget')
}

page(1140,'Where did each engine win?','Sorted by input length within each answer cap. Bars show time saved by '+names[1]+' per full HTTP request.')
const sorted=pairs.toSorted((a,b)=>a.cap-b.cap||a.a[1].input-b.a[1].input)
const columns=[['ID',40],['Input',178],['Cap',256],['Actual',345],['First token · ms',502],['Est. decode · tok/s',716],['vs previous',943],['vs Uzu',1160]]
columns.forEach(([label,x],i)=>text(x,164,label,17,ink,true,i?'middle':'start'))
for(const x of [502,716])text(x,190,decode?'Prior / New / Uzu':ffn?'Prior / Fused / Uzu':'Old / Mojo / Uzu',15,note,false,'middle')
text(345,190,decode?'New':ffn?'Fused':'Mojo',15,note,false,'middle')
const scale=Math.ceil(Math.max(...pairs.flatMap(t=>[Math.abs(t.prior),Math.abs(t.uzu)]))/10)*10
for(const x of [914,1130]){
  text(x,190,'±'+scale+'%',14,note,false,'middle')
  rect(x,201,1,870,note)
}
sorted.forEach((r,i)=>{
  const y=220+i*29
  if(i%10===0)rect(40,y-19,1200,1,rule)
  text(40,y,r.index+'  '+r.lang,15)
  const mark=r.a[1].sha===r.a[2].sha?'':r.a[1].trim===r.a[2].trim?' *':' †'
  for(const [x,v] of [[178,r.a[1].input],[256,r.cap],[345,r.a[1].n+mark],[502,r.a.map(a=>a.ttft.toFixed()).join(' / ')],[716,r.a.map(a=>a.tps?.toFixed(1)??'–').join(' / ')]])
    text(x,y,v,15,ink,false,'middle')
  for(const [x,v] of [[914,r.prior],[1130,r.uzu]]){
    const w=v*72/scale
    rect(x+Math.min(0,w),y-12,Math.abs(w),13,w>0?green:orange)
    text(x+128,y,pct(v),15,w>0?green:orange,true,'end')
  }
})
text(40,1105,'Right of zero favors '+names[1]+'. Reply comparison with Uzu     * trailing whitespace only     † other difference',17,note)
save('pairs')

// A length control uses the same frozen HTTP runner, independently from natural questions.
if(existsSync(dir+'/lengths/one.jsonl')){
  const records=f=>read('lengths/'+f+'.jsonl').trim().split('\n').map(JSON.parse)
  const {list}=JSON.parse(read('lengths/sources.json'))
  const sessions=records('sessions'),runs=[...records('chats'),...records('one')]
  assert.equal(sessions.length,6)
  sessions.forEach((t,i)=>{
    assert(t.ok&&(!i||sessions[i-1].end<=t.begin))
    assert.equal(t.arm,list.find(r=>r.block===t.block).order[i%3])
  })
  const complete=read('lengths/server.log').split('\n').filter(l=>l.includes('] completed'))
  assert(complete.length===2*list.length+2&&complete.every(l=>l.includes('(0 cached')))
  for(const r of runs)assert(r.n===1&&r.cap===1&&r.input===list[r.index].length&&r.ms>0)
  const points=Object.values(Object.groupBy(runs,r=>r.input)).map(group=>{
    const series=arms.map(k=>{
      const g=group.filter(r=>r.arm===k)
      assert(g.length===4&&g.filter(r=>r.block===0).length===2)
      const med=k=>median(g.map(r=>r[k]))
      return {ms:med('ms'),ttft:med('ttft'),times:g.map(r=>r.ms)}
    })
    return {n:group[0].input,series}
  })
  assert.equal(points.length,list.length/2)
  writeFileSync(dir+'/lengths/stats.json',JSON.stringify(points,null,2)+'\n')
  page(875,'How does input length affect the first token?','Synthetic prompts with the same repeated word. Four warm, uncached one-token HTTP requests per point, in two orders.')
  key(165)
  text(1240,165,'Small dots show each run. Diamonds mark medians.',16,note,false,'end')
  const panel=(x,w,group,title)=>{
    text(x,221,title,20,ink,true)
    const step=w/group.length
    const top=Math.max(...group.flatMap(p=>p.series.flatMap(r=>r.times)))
    const tick=100*Math.ceil(top/500)
    const ypos=v=>601-360*v/(tick*5)
    for(let j=0;j<=5;j++){
      const y=ypos(j*tick)
      rect(x,y,w,1,rule)
      text(x-10,y+5,j*tick,14,note,false,'end')
    }
    for(const [i,p] of group.entries()){
      const cx=x+step*(i+.5)
      text(cx,628,p.n,16,ink,true,'middle')
      for(const [k,r] of p.series.entries()){
        const a=cx+(k-1)*step*.24,y=ypos(r.ms),c=colors[k]
        const t=r.times.map(ypos)
        rect(a-.5,Math.min(...t),1,Math.max(...t)-Math.min(...t),c)
        t.forEach((v,j)=>circle(a+(j-1.5)*3,v,2.5,c))
        svg+='<path d="M'+a+' '+(y-7)+'l7 7 -7 7 -7 -7Z" fill="'+c+'" stroke="white"/>'
        text(cx,678+k*27,r.ms.toFixed(),15,c,true,'middle')
      }
    }
  }
  const short=points.filter(p=>p.n<=65),rest=points.slice(short.length)
  panel(85,670,short,'16–65 input tokens   /   ms')
  panel(830,410,rest,'80–256 input tokens   /   ms')
  text(40,781,'Each number is the median time in milliseconds, in legend order. Panels use different vertical scales.',17,note)
  text(40,815,'This isolates length and tile boundaries. The 30 human questions are scored separately.',17,note)
  save('lengths/latency')
}
