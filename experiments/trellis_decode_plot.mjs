import {median} from './step_stats.mjs'

export function decodePlots({page,save,text,rect,circle,read,s,p,pairs,colors,ink,note,light,rule,green,orange,pct,bars,key}){
  const d=JSON.parse(read('kernels.json'))
  const arms=['prior','lab','uzu']
  const center=(x,y,t,c=ink,b=false,size=17)=>text(x,y,t,size,c,b,'middle')
  const color=v=>v>0?green:orange
  const cells=(v,x,y,w)=>{
    rect(x-w/2+2,y-23,w-4,32,Math.abs(v)<1?light:v>0?'#d8f1e8':'#fbe5da')
    center(x,y,pct(v),color(v),true)
  }
  page(1048,'When does sharing activations help?', 'Same compressed weights and signed input. Each cell gives median paired GPU time saved against four rows per SIMD group.')
  text(40,169,'Projection',18,note,true)
  const variants=['narrow','big','bigtiny','maxrows','widebigsmall']
  const fields=['2 rows','8 rows','8 rows','16 rows','8 aligned']
  const subs=['128 threads','128 threads','32 threads','128 threads','64 threads']
  const labels={head26:'Vocabulary · 2/6',up26:'Gate + up · 2/6',up48:'Gate + up · 4/8',down26:'Down · 2/6',down48:'Down · 4/8',in26:'Mixer input · 2/6',in48:'Mixer input · 4/8',out26:'Mixer output · 2/6'}
  fields.forEach((v,i)=>{
    center(403+181*i,165,v,ink,true,19)
    center(403+181*i,192,subs[i],note,false,16)
  })
  Object.entries(labels).forEach(([op,label],j)=>{
    const y=235+j*37
    text(40,y,label,18,ink,true)
    variants.forEach((mode,i)=>{
      const m=i===0?d.sweeps.layout:d.sweeps.rows
      cells(m[mode][op].paired,403+181*i,y,180)
    })
  })
  text(40,548,'2/6 and 4/8 denote values per state and transition bits. Twenty passes per cell. Narrow and aligned layouts were diagnostic.',16,note)
  rect(40,578,1200,1,rule)
  text(40,624,'Does the gain survive a complete request?',24,ink,true)
  text(40,661,'Six known prompts, two orders. The first five rows switch one or more projections in the same warm process.',18,note)
  const rows=[['Vocabulary only',1],['Gate + up only',2],['Mixer input only',4],['All three',7],['All projections',15],['Aligned weights',-1],['All projections',-2]]
  ;['Token cap','Request','Decode per token','Request wins'].forEach((t,i)=>center(485+i*210,710,t,note,true))
  rows.forEach(([name,id],i)=>{
    const y=751+i*34+(i>4?13:0)
    if(i===5)rect(40,y-31,1200,1,rule)
    const r=id>0?d.screens[id]:id===-1?d.aligned:d.compact
    text(40,y,name,18,ink,id===15||id===-2)
    center(485,y,id>0?10:24)
    cells(r.full.paired,695,y,155)
    cells(r.decode.paired,905,y,155)
    center(1115,y,r.full.wins+' / '+r.full.n)
  })
  text(40,1015,'The last two rows use separate processes in A/B/B/A order. The 30 fresh chats are scored independently.',17,note)
  save('kernels')

  page(851,'What did the new layout cost?', 'Worker memory after a request and launch through an eight-token warm-up. Both lab measurements exclude the HTTP adapter.')
  key(165)
  bars(40,214,382,'Physical footprint · GB',arms.map(k=>p[k].footprint/1e9))
  bars(450,214,382,'Resident size · GB',arms.map(k=>p[k].rss/1e9))
  bars(855,214,382,'Launch + warm-up · s',arms.map(k=>s.launch[k].throughWarm/1000))
  rect(40,365,1200,1,rule)
  text(40,408,'Where did the GPU spend time during decode?',23,ink,true)
  text(40,443,'Metal stage timestamps from separate calibration runs. Each bar is the median of 24 single-token steps.',17,note)
  const keys=['up','down','in','out','head','rotateQ','delta','other']
  const names=['Gate + up','Down','Mixer in','Mixer out','Vocabulary','Rotate','State','Other']
  const stages=['prior','lab'].map(a=>s.stages['stages-'+a][1])
  const peak=Math.max(...stages.flatMap(t=>keys.map(k=>t[k])))
  keys.forEach((k,i)=>{
    for(let a=0;a<2;a++){
      const v=stages[a][k],h=215*v/peak,x=68+i*150+a*52
      rect(x,717-h,47,h,colors[a])
      center(x+23,705-h,v.toFixed(2),colors[a],true,16)
    }
    center(117+i*150,750,names[i],ink,true)
  })
  text(40,814,'Milliseconds per step. Encoder timestamps add overhead. These diagnostic timings are sensitive to GPU clock changes.',17,note)
  save('cost')

  page(947,'Was the lead stable across launches?', 'Block medians compare the same questions on fresh processes. Positive means the eight-row worker finished sooner.')
  const groups=Object.values(Object.groupBy(pairs,t=>t.block))
  const diff=groups.map(g=>['prior','uzu'].map(k=>median(g.map(t=>t[k]))))
  const top=10*Math.ceil(Math.max(10,...diff.flat().map(Math.abs))/10)
  const titles=['vs previous fused','vs stock Uzu']
  const codes={lab:'New',prior:'Prior',uzu:'Uzu'}
  text(40,177,'Block',17,note,true)
  text(130,177,'Load order',17,note,true)
  center(385,177,'Chats',note,true)
  for(const [j,title] of titles.entries()){
    const x=644+403*j
    center(x,171,title,ink,true,19)
    for(const k of [-1,0,1]){
      center(x+k*128,204,(top*k)+'%',note,false,15)
      rect(x+k*128,225,1,421,k?rule:ink)
    }
    rect(x+1280/top,225,1.5,421,green)
    for(let i=0;i<12;i++){
      const y=244+35*i,t=groups[i][0],v=diff[i][j]
      if(j===0){
        text(40,y+5,i+1,17,ink,true)
        text(130,y+5,t.order.map(k=>codes[k]).join(' → '),17)
        center(385,y+5,groups[i].length)
      }
      const w=v*128/top
      rect(x+Math.min(0,w),y-7,Math.abs(w),14,color(v))
      text(x+193,y+6,pct(v),16,color(v),true,'end')
    }
  }
  text(40,686,'The green line marks 10% time saved. Every engine served five chats in each of the six load orders.',17,note)
  rect(40,715,1200,1,rule)
  text(40,758,'Does a single block drive the result?',22,ink,true)
  for(const [j,k] of ['prior','uzu'].entries()){
    const x=40+j*613,v=s.sensitivity[k]
    text(x,806,titles[j],18,note,true)
    text(x,845,v.blocksWon+' / 12 blocks won',24,ink,true)
    text(x,885,'Leave-one-block-out range    '+v.dropOneBlockRange.map(pct).join(' to '),18,note)
  }
  save('stability')

  page(864,'How often did each build clear a given target?', 'Each point counts the chats meeting a full-request time saving against stock Uzu. Both curves use the same 30 prompts.')
  const x=t=>108+33*(t+10),y=n=>580-n*12
  for(let t=-10;t<=20;t+=5){
    rect(x(t),214,t===10?2:1,366,t===10?green:t===0?note:rule)
    center(x(t),607,t+'%',t===10?green:note,t===10)
  }
  for(let n=0;n<=30;n+=5){
    rect(108,y(n),990,1,n===15?note:rule)
    text(86,y(n)+5,n,16,note,false,'end')
  }
  text(40,180,'Chats meeting threshold',17,ink,true)
  for(const [j,k] of ['prior','lab'].entries()){
    const a=s.coverage[k],c=colors[j]
    rect(433+j*312,166,20,14,c)
    text(462+j*312,180,(j?'Eight-row Mojo':'Prior fused')+'    '+a[20]+' / 30 at 10%',17,c,true)
    for(let i=0;i<a.length;i++){
      const px=x(i-10),py=y(a[i])
      if(i){
        const prev=y(a[i-1])
        rect(px-33,prev-1,33,3,c)
        rect(px,prev,2,py-prev,c)
      }
      circle(px,py,i===20?7:4,c)
    }
  }
  text(108,653,'Required time saved per question',18,note)
  const r=s.target
  rect(40,682,1200,1,rule)
  const panels=[['Reached 10%',s.coverage.lab[20]+' / 30'],
                ['If first-token wait vanished',r.afterZeroFirst+' / 30'],
                ['Median gap per decode step',r.pairedMsPerStep.toFixed(2)+' ms']]
  panels.forEach(([label,val],i)=>{
    text(40+410*i,728,label,18,note,true)
    text(40+410*i,774,val,29,ink,true)
  })
  text(40,829,'The last two figures are hypothetical. A positive gap is extra time to save per step at fixed output lengths and first-token times.',16,note)
  save('coverage')
}
