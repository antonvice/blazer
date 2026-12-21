// Regenerate the figures from validated reports, without loading a model.
import fs from 'node:fs'
const dir=process.argv[2]
const read=name=>JSON.parse(fs.readFileSync(dir+'/'+name+'.json'))
const s=read('summary'),stock='stock-fresh-q4',d3='mtp3-kv-q4'
const ink='#152f45',quiet='#546b7d',rule='#d7e3eb',teal='#00756e',purple='#6551aa',orange='#b05421'
const pct=n=>(n>0?'+':'')+n.toFixed(1)+'%'
let svg
function text(x,y,value,size=16,color=ink,bold=false,anchor='start'){
  svg.push('<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+size+'" fill="'+color+'" font-weight="'+(bold?700:400)+'">'+value+'</text>')
}
function rect(x,y,w,h,fill){
  svg.push('<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+fill+'"/>')
}
function start(h,title,sub,precision='Q4_K_M'){
  svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">']
  rect(0,0,1120,h,'white')
  text(42,38,'QWEN3.5-4B    /    APPLE M4    /    '+precision,14,teal,true)
  text(42,80,title,30,ink,true)
  text(42,113,sub,17,quiet)
}
function save(name){
  fs.writeFileSync(dir+'/'+name+'.svg',svg.join('\n')+'\n</g></svg>\n')
}
function paired(name,title,sub,rows,footer){
  const values=rows.flatMap(r=>r.data.changes)
  const tick=Math.ceil((Math.max(...values,0)-Math.min(...values,0))/90)*10
  const lo=Math.floor(Math.min(0,...values)/tick)*tick,hi=Math.ceil(Math.max(0,...values)/tick)*tick
  const x=d=>343+504*(d-lo)/(hi-lo)
  const axis=182+rows.length*58
  start(axis+133,title,sub)
  text(42,155,'Paired metric',15,quiet,true)
  text(953,155,'Median',15,quiet,true,'end')
  text(1078,155,'Wins',15,quiet,true,'end')
  for(let t=lo;t<=hi;t+=tick){
    rect(x(t),172,t===0?2:1,axis-172,t===0?ink:rule)
    text(x(t),axis+23,t+'%',14,t===0?ink:quiet,false,'middle')
  }
  for(const [i,{name,detail,data,color}] of rows.entries()){
    const y=202+i*58
    text(42,y-1,name,17,color,true)
    text(42,y+18,detail,14,quiet)
    rect(x(Math.min(...data.changes)),y,x(Math.max(...data.changes))-x(Math.min(...data.changes)),1.2,color)
    data.changes.forEach((d,j)=>svg.push('<circle cx="'+x(d)+'" cy="'+(y+((j%5)-2)*5)+'" r="4.2" fill="'+color+'" stroke="white" stroke-width="1"/>'))
    rect(x(data.pct)-1.7,y-15,3.4,30,color)
    text(953,y+6,pct(data.pct),18,color,true,'end')
    text(1078,y+6,data.wins+' / '+data.changes.length,17,ink,false,'end')
  }
  rect(42,axis+43,1036,1,rule)
  text(42,axis+77,footer,16,ink,true)
  text(42,axis+107,'Each dot is one paired request. The short vertical marks show medians. Pairing uses the same prompt and round.',15,quiet)
  save(name)
}
const rows=[]
for(const [k,label,color] of [['ttft_ms','First text · lower is better',orange],['decode_tps','Decode rate · higher is better',teal],['ms','Total time · lower is better',purple]]){
  for(const i of [1,2,3])rows.push({name:label,detail:'Draft depth '+i,color,data:s.combined.pairs['mtp'+i+'-kv-q4_vs_'+stock][k]})
}
paired('depth','How much does deeper speculation help?',
  'Compact MTP vs tuned stock llama.cpp · eight conversations, four rotations per prompt · 24 or 32 output tokens',rows,
  'Wins count faster requests for each metric separately. First text and total time include loopback streaming.')
if(s.kernels){
  const tests=[]
  for(const [arm,label,color] of [[d3,'Depth 3 vs stock',ink],['mtp3-delta-q4','Recurrent + activation',teal],['mtp3-expand-q4','Cached gate and up',purple]]){
    for(const [b,detail] of [['prompt','Original chats'],['second','Second set']]){
      tests.push({name:label,detail:detail+' · first text',color,
        data:s[b].pairs[arm+'_vs_'+(arm===d3?stock:d3)].ttft_ms})
    }
    if(arm!==d3)tests.push({name:label,detail:'Both sets · total time',color,data:s.kernels.pairs[arm+'_vs_'+d3].ms})
  }
  paired('first','Can Mojo shorten the wait for first text?',
    'First two rows compare depth three with stock. The other rows change only the prompt kernels at depth three.',tests,
    'Lower times are better. Preparing 64 half-precision matrices uses 2.81 GiB more memory. Warm-up is excluded.')
}

const profile=read('profile'),ops=read('ops')
start(710,'Where prompt time goes','Stock Metal group timings include synchronization. Each bar averages two profiles with reversed input order.')
const parts=[
  ['gate up activation','Gate, up and activation',teal],['down residual','Down and residual','#419e97'],
  ['delta','Recurrent update',purple],['other','Other operations','#d5e1eb']]
parts.forEach(([,label,c],i)=>{
  const x=[42,328,608,874][i]
  rect(x,145,14,14,c)
  text(x+23,158,label,16,ink)
})
for(const [i,n] of [48,112,512].entries()){
  const g=profile.groups[n].pct
  const y=189+i*61
  text(42,y+26,n+' tokens',17,ink,true)
  let x=169
  for(const [key,,c] of parts){
    const width=key==='other'?1076-x:g[key]*9.07
    rect(x,y,width-1,39,c)
    text(x+width/2,y+26,(width/9.07).toFixed(1)+'%',17,key==='other'?ink:'white',true,'middle')
    x+=width
  }
}
rect(42,386,1036,1,rule)
text(42,427,'Isolated GPU operators vs the stock dispatch',23,ink,true)
text(42,459,'One warmed graph at a time · median paired time change across 12 rotations · lower is better',16,quiet)
const cells=[['delta','2','Two-row recurrent'],['activation','4','SwiGLU, width 4'],['matrix','half','Cached gate matrix']]
cells.forEach(([,,label],i)=>text(332+i*290,502,label,16,quiet,true,'middle'))
for(const [i,n] of [48,112,512].entries()){
  const y=517+i*44
  text(42,y+25,n+' tokens',17,ink,true)
  cells.forEach(([op,mode],j)=>{
    const t=ops.find(t=>t.op===op&&t.n===n).summary[mode].pct
    rect(200+j*290,y,264,37,t<0?'#e1f3ef':'#f9eee9')
    text(332+j*290,y+25,pct(t),17,t<0?teal:orange,true,'middle')
  })
}
text(42,684,'The matrix test uses the first gate only. It excludes unpacking and cannot predict the cost of keeping all layers resident.',15,quiet)
save('profile')

if(s.live && s.repeat){
  const key=d3+'_vs_'+stock
  const names={dinner:'Recipe',followup:'Rainy afternoon',explain:'Database index',writing:'Hotel story',
    garden:'Herb garden',train:'Late train',baking:'Dense bread',scene:'Laundromat story',
    move:'Moving apartments',piano:'Piano practice',story:'Airport story',trees:'Tree colors · Chinese'}
  const data=[s.repeat,s.live].flatMap(block=>{
    const pair=block.pairs[key]
    return Object.keys(pair.ms.byTask).map(t=>({
      name:names[t],values:[-pair.ttft_ms.byTask[t],pair.decode_tps.byTask[t],-pair.ms.byTask[t]]}))
  })
  start(848,'Where does depth three help?',
    'Median paired improvement against stock llama.cpp · positive numbers always favor compact MTP')
  const size=Math.max(10,...data.flatMap(d=>d.values.map(Math.abs)))
  const colors=[orange,teal,purple]
  for(const [i,t] of ['Less time to first text','Faster decode','Less total time'].entries())text(398+269*i,154,t,16,colors[i],true,'middle')
  for(const [i,{name,values}] of data.entries()){
    const y=224+44*i+(i>=8?58:0)
    if(i===0||i===8){
      rect(42,y-52,1036,1,rule)
      text(42,y-27,i===0?'Eight pairs per prompt · two four-server studies':'Two pairs per prompt · public CLI vs stock, no stage timers',15,quiet,true)
    }
    text(42,y+7,name,17,ink,true)
    for(const [j,v] of values.entries()){
      const zero=362+269*j,span=83*v/size
      rect(zero-83,y-1,166,2,rule)
      rect(zero,y-13,1,26,quiet)
      rect(zero+Math.min(0,span),y-7,Math.abs(span),14,v>0?colors[j]:'#8597a4')
      text(zero+154,y+6,pct(v),16,v>0?colors[j]:quiet,true,'end')
    }
  }
  rect(42,794,1036,1,rule)
  text(42,824,'Bars use the same scale. Gray bars mark regressions. The public CLI results are excluded from the main estimate.',15,quiet)
  save('workloads')
}

if(fs.existsSync(dir+'/bf16.json')){
  const bf=read('bf16')
  start(687,'How does deeper MTP compare with MAX?',
    'BF16 targets · four different conversations, forward and reverse order · 24 output tokens each','BF16')
  const names=[['stock-bf16','llama.cpp',ink],['max-bf16','Modular MAX',purple],
               ['native-bf16','Native Mojo graph',quiet],['mtp3-compact-bf16','Native + MTP 3',teal]]
  const high=Math.max(...bf.rows.map(r=>r.ms)),maxRate=Math.max(...bf.rows.map(r=>r.decode_tps))
  const median=a=>{const v=a.toSorted((x,y)=>x-y);return (v[1]+v[2])/2}
  text(42,156,'Engine',15,quiet,true)
  text(271,156,'First text and complete time',15,quiet,true)
  text(722,156,'First',15,quiet,true,'end')
  text(865,156,'Total',15,quiet,true,'end')
  text(1060,156,'Decode',15,quiet,true,'end')
  const x=ms=>271+370*ms/high
  for(const [i,[k,name,c]] of names.entries()){
    const y=209+i*95,a=bf.arms[k]
    rect(42,y-31,1035,1,rule)
    text(42,y+1,name,19,c,true)
    text(42,y+25,k==='stock-bf16'?'Reference text':bf.pairs[k+'_vs_stock-bf16'].matches+' / 8 match stock text',15,quiet)
    rect(271,y-10,x(a.ms)-271,23,'#d8e3eb')
    rect(271,y-10,x(a.ttft_ms)-271,23,c)
    for(const blk of ['forward','reverse']){
      const subset=bf.rows.filter(r=>r.arm===k&&r.block===blk)
      const value=median(subset.map(r=>r.ms))
      rect(x(value)-1,y-14,2,31,ink)
    }
    text(722,y+7,Math.round(a.ttft_ms)+' ms',17,c,true,'end')
    text(865,y+7,(a.ms/1000).toFixed(2)+' s',17,c,true,'end')
    text(1060,y+7,a.decode_tps.toFixed(2)+' tok/s',17,c,true,'end')
    rect(893,y+20,167*a.decode_tps/maxRate,4,c)
  }
  rect(42,562,1035,1,rule)
  text(42,596,'Colored bars end at first visible text. The pale part continues to stream completion. All values are medians.',15,ink,true)
  text(42,626,'The two markers show the complete-time median for each run order. Only MTP uses the Q4_K_M draft head.',15,quiet)
  text(42,652,'Each server ran separately. Comparing BF16 to Q4_K_M directly would conflate engine and precision differences.',15,quiet)
  save('engines')
}
