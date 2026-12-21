import {median} from './step_stats.mjs'

export function ffnPlots({page,save,text,rect,circle,read,s,p,pairs,colors,ink,note,light,rule,green,orange,pct,decode}){
  const stock=p.vs_uzu,ms=stock.ms
  page(928,'How often did we save 10% against Uzu?', 'Each dot is one full HTTP request against the same question. Positive values favor the '+(decode?'eight-row':'fused')+' worker.')
  const indicators=[
    ['Faster replies',ms.wins+' / 30'],['Saved at least 10%',ms.ten+' / 30'],
    ['Median time saved',pct(ms.paired)],['95% paired interval',ms.ci95.map(pct).join(' to ')]
  ]
  indicators.forEach(([label,value],i)=>{
    const x=40+i*293
    text(x,177,label,18,note,true)
    text(x,218,value,29,ink,true)
  })
  const comparisons=[['All 30 chats',ms],['Same output length',stock.equal],['Identical reply text',stock.identical],['Backend estimate',s.native.ms]]
  const step=5
  const domain=[-10,20,...pairs.map(t=>t.uzu),...comparisons.flatMap(([,v])=>v.ci95)]
  const lo=step*Math.floor(Math.min(...domain)/step),hi=step*Math.ceil(Math.max(...domain)/step)
  const x=v=>262+702*(v-lo)/(hi-lo)
  const tick=step*Math.ceil((hi-lo)/(step*9))
  rect(x(10),281,x(hi)-x(10),246,'#e2f2eb')
  for(let t=0;t<=hi;t+=tick)label(t)
  for(let t=-tick;t>=lo;t-=tick)label(t)
  function label(t){
    rect(x(t),281,1,246,t?rule:ink)
    text(x(t),269,t+'%',15,note,false,'middle')
  }
  rect(x(10),281,2,246,green)
  text(1065,265,'Median',16,note,true,'middle')
  text(1185,265,'≥ 10%',16,note,true,'middle')
  for(const [i,cap] of [128,256,512].entries()){
    const g=pairs.filter(t=>t.cap===cap).toSorted((a,b)=>a.uzu-b.uzu)
    const y=324+i*80
    text(40,y+5,cap+' token cap',20,ink,true)
    // Stagger close observations without moving their x coordinates.
    const last=[]
    for(const t of g){
      const px=x(t.uzu)
      let k=last.findIndex(a=>px-a>=16)
      if(k<0)k=last.length
      last[k]=px
      const dy=[0,-15,15,-30,30,-8,8,-23,23,0][k]
      circle(px,y+dy,6,t.uzu<0?orange:t.uzu<10?colors[0]:green)
    }
    text(1065,y+6,pct(median(g.map(t=>t.uzu))),18,ink,true,'middle')
    text(1185,y+6,g.filter(t=>t.uzu>=10).length+' / 10',18,green,true,'middle')
  }
  text(40,586,'Do timing boundaries or reply lengths change the conclusion?',23,ink,true)
  text(40,619,'Dots show paired medians. Lines show 95% intervals. The vertical markers are zero and the 10% goal.',17,note)
  for(const v of [0,10])rect(x(v),647,1.5,177,v?green:ink)
  for(const [i,[label,r]] of comparisons.entries()){
    const y=670+43*i
    text(40,y+5,label,17,ink,true)
    const [a,b]=r.ci95
    rect(x(a),y-2,x(b)-x(a),4,green)
    for(const v of [a,b])rect(x(v),y-7,2,14,green)
    circle(x(r.paired),y,7,green)
    text(1240,y+6,pct(r.paired)+'   ['+pct(a)+', '+pct(b)+']',17,ink,true,'end')
  }
  text(40,876,'Backend estimate compares worker time with Uzu’s rounded first-token time plus reported decode duration.',17,note)
  save('target')
  if(decode)return

  page(844,'How much did the new kernels add?', 'Same questions, same output caps. The top panel compares full HTTP requests. The bottom panel compares the two lab builds.')
  const levels=[['Prior packed vs Uzu',s.priorVsUzu],['Fused Mojo vs Uzu',ms],['Fused Mojo vs prior packed',p.vs_prior.ms]]
  const position=v=>630+v*35
  for(let v=-5;v<=10;v+=5){
    rect(position(v),190,1,176,v?rule:ink)
    text(position(v),178,v+'%',17,note,true,'middle')
  }
  for(const [i,[label,r]] of levels.entries()){
    const y=220+i*57
    text(40,y+5,label,20,ink,true)
    const [a,b]=r.ci95.map(position)
    rect(a,y-2,b-a,4,green)
    for(const v of [a,b])rect(v,y-7,2,14,green)
    circle(position(r.paired),y,7,green)
    text(1110,y+6,pct(r.paired),19,ink,true,'end')
    text(1240,y+6,r.wins+'/30 wins',17,ink,false,'end')
  }
  text(40,405,'Positive means less time. Lines show 95% paired bootstrap intervals. The interval for the incremental gain crosses zero.',17,note)
  rect(40,436,1200,1,rule)
  text(40,482,'Where narrower tiles applied',23,ink,true)
  text(40,517,'Grouped by final prompt chunk length. Paired median savings against the previous packed worker.',17,note)
  const columns=[40,457,664,886,1122]
  ;['Final prompt chunk','Chats','Backend first token','One-token HTTP','Full request'].forEach((label,i)=>text(columns[i],566,label,17,note,true,i?'middle':'start'))
  for(const [i,[key,label]] of [['24','17–24 tokens  ·  tile 32 → 24'],['48','33–48 tokens  ·  tile 64 → 48'],['unchanged','All unchanged tile sizes']].entries()){
    const g=s.byTile[key],y=610+54*i
    rect(35,y-29,1210,44,i===2?light:'#e1f0ed')
    text(40,y,label,18,ink,true)
    text(columns[1],y,g.n,18,ink,true,'middle')
    ;['ttft','probe','ms'].forEach((field,j)=>{
      const v=g.vs_prior[field].paired
      text(columns[2+j],y,pct(v),19,v>0?green:orange,true,'middle')
    })
  }
  text(40,784,'Exploratory subgroups. All three groups also use fused decode, so these rows cannot isolate the effect of tiling alone.',17,note)
  save('impact')
  const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
  page(906,'Which changes survived longer replies?','Calibration only. Each variant ran twice on six known questions. Bars show median paired time saved over packed Mojo.')
  text(40,176,'Complete request time saved',22,ink,true)
  const modes=[[7,'Fused gate + tiles'],[15,'Add residual fusion'],[31,'Also delay bias correction']]
  const screens=['combined','confirm'].map(rows)
  const points=screens.map(g=>modes.map(([plan])=>{
    const a=g.filter(r=>r.plan===plan)
    return median(a.map(r=>100*(1-r.ms/g.find(t=>!t.plan&&t.i===r.i&&t.round===r.round).ms)))
  }))
  const bound=5*Math.ceil(Math.max(...points.flat().map(Math.abs))/5)
  for(const [i,values] of points.entries()){
    const cx=548+i*460
    text(cx,213,i?'40-token cap':'16-token cap',18,ink,true,'middle')
    rect(cx,230,1,147,ink)
    for(const [j,v] of values.entries()){
      const y=256+j*48,w=150*v/bound
      if(!i)text(40,y+6,modes[j][1],18,j?ink:green,true)
      rect(cx+Math.min(0,w),y-11,Math.abs(w),22,v>0?green:orange)
      text(cx+w+(w>0?9:-9),y+6,pct(v),17,ink,true,w>0?'start':'end')
    }
  }
  rect(40,401,1200,1,rule)
  text(40,449,'GPU time and dispatch count',22,ink,true)
  text(40,482,'Separate encoder timestamps on repeated inputs. Each column reports the median across observations in milliseconds.',17,note)
  const labels=['Plan','24-token input','32-token input','35-token input','Decode step','Dispatches / step']
  const xpos=[40,393,568,743,921,1130]
  labels.forEach((l,i)=>text(xpos[i],535,l,16,note,true,i?'middle':'start'))
  for(const [i,[plan,label]] of [[0,'Prior packed'],[4,'Tiles alone'],...modes].entries()){
    const g=rows('stages-'+plan),y=577+i*45
    rect(35,y-27,1210,40,plan===7?'#dceee9':i%2?light:'#fbfcfe')
    const timing=n=>median(g.filter(t=>t.count===n).map(r=>Object.values(r.ms).reduce((a,b)=>a+b,0))).toFixed(2)
    const values=[label,...[24,32,35,1].map(timing),g.find(r=>r.count===1).dispatches]
    values.forEach((v,j)=>text(xpos[j],y,v,17,plan===7?green:ink,plan===7,j?'middle':'start'))
  }
  text(40,818,'The selected plan is highlighted. It uses a 24-token tile for 17–24 inputs and a 48-token tile for 33–48 inputs.',17,note)
  text(40,853,'Profiling splits command encoders and adds overhead. These measurements are separate from the 30 fresh chats.',17,note)
  save('calibration')
}
