// Use only checked per-chat and per-layer measurements.
import {readFileSync,writeFileSync} from 'node:fs'
const dir=process.argv[2]
const read=name=>JSON.parse(readFileSync(dir+'/'+name+'.json'))
const ink='#152d43',pale='#61778a',line='#d7e1e7',green='#007465',amber='#b04b28',blue='#395fa8',grey='#8ba0b2'
let svg
const fmt=n=>(n>0?'+':'')+n.toFixed(Math.abs(n-10)<.05?2:1)+'%'
function label(x,y,t,size=17,c=ink,weight=400,anchor='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+weight+'" fill="'+c+'" text-anchor="'+anchor+'">'+t+'</text>\n'
}
function rect(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>\n'}
function dot(x,y,r,c){svg+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>\n'}
function start(h,tag,title,sub){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  rect(0,0,1200,h,'#fff')
  label(40,39,'QWEN3.5-4B    /    APPLE M4    /    '+tag,16,green,700)
  label(40,89,title,35,ink,700)
  label(40,125,sub,19,pale)
  rect(40,147,1120,1,line)
}
function write(name){writeFileSync(dir+'/'+name+'.svg',svg+'</g></svg>\n')}
function operators(){
  const trace=read('profile'),bench=read('micro')
  const a=trace['split-plain'].breakdown,b=trace['split-halt'].breakdown
  const [base,pick]=bench.pair.summary
  start(688,'Q4_K_M   /   ONE TOKEN','Where the time goes after speculation stops',
    'Positions 95–592 matched all 498 ordinary input tokens. Draft time was zero after shutdown.')
  label(40,190,'Share of synchronized layer time',22,ink,700)
  dot(47,222,6,grey); label(63,228,'Plain',16)
  dot(155,222,6,green);label(171,228,'After shutdown',16)
  const stages=['Recurrent blocks','Full attention','Gate + up + SwiGLU','Down + residual','Vocabulary']
  stages.forEach((s,i)=>{
    const y=264+i*57
    label(40,y+12,s,17)
    for(const [v,dy,c] of [[a[i].pct,-8,grey],[b[i].pct,10,green]]){
      rect(229,y+dy,7.8*v,13,c)
      label(237+7.8*v,y+dy+12,v.toFixed(1)+'%',15,c===green?green:pale,600)
    }
  })
  rect(578,172,1,371,line)
  label(615,190,'Effective input bandwidth',22,ink,700)
  label(615,226,'849 MB per pass   /   GB per second',16,pale)
  const rows=bench.screen.summary.concat([{name:'Checksum',gbps:bench.readGbps}])
  const scale=290/Math.max(...rows.map(r=>r.gbps))
  rows.forEach(({slot,name,gbps},i)=>{
    const y=249+27*i,c=slot===bench.winner?green:slot===-1?ink:slot===undefined?blue:grey
    label(615,y+14,name,16,c===grey?pale:c,600)
    rect(746,y,gbps*scale,16,c)
    label(758+gbps*scale,y+14,gbps.toFixed(1),16,ink,600)
  })
  rect(40,557,1120,1,line)
  label(40,594,'Fresh 48-pair check',19,ink,700)
  label(245,594,'Metal '+base.ms.toFixed(2)+' ms    /    Mojo '+pick.name+' '+pick.ms.toFixed(2)+' ms    /    '+fmt(pick.saved)+' paired time saved',19)
  label(40,633,'Left   ·   16 sampled positions per path. Synchronization adds overhead. The first two groups include normalization.',16,pale)
  label(40,660,'Right   ·   32 distinct gate + up pairs. Logical bytes per elapsed time. The separate checksum omits FFN arithmetic.',16,pale)
  write('profile')
}
const names=['AI forecast','PC assembly','Walking in France','ML libraries','Romeo essay','Asking for help','PyGame demo','Image upscaling','Planet table','Steel properties','Film photography','Memoir','Teaching a cat','Oceans','Calculus','1950s culture']
function chats(tag){
  const bf=tag==='bf'
  const {metrics,comparisons}=read(tag+'-summary')
  const {summary:s,byChat:points}=comparisons[0]
  const [a,b]=[metrics[s.a],metrics[s.b]]
  const rival=bf?'MAX':'stock llama.cpp'
  const test=bf?'Our BF16 build':'Mojo Q4_K'
  start(940,(bf?'BF16   /   MAX':'Q4_K_M   /   LLAMA.CPP')+'   /   16 PUBLIC CHATS',
    test+' vs '+rival+' on 64-token chats',
    'Paired median time saved   '+fmt(s.saved)+'      •      '+s.chats.wins+'/16 faster      •      '+s.chats.ten+'/16 saved at least 10%')
  const chartStart=239,chartEnd=868,w=chartEnd-chartStart
  const bound=Math.ceil(Math.max(15,...points.flatMap(p=>[Math.abs(p.lo),Math.abs(p.hi)]))/10)*10
  const x=v=>chartStart+w*(1+v/bound)/2
  label(chartStart,185,'← Slower',16,amber,600)
  label(chartEnd,185,'Faster →',16,green,600,'end')
  label(40,215,'Chat topic',16,pale,600)
  label(986,215,'Time saved',16,pale,600,'end')
  label(1158,215,'Decode rate Δ',16,pale,600,'end')
  for(const tick of [-bound,-bound/2,0,10,bound]){
    label(x(tick),215,tick+'%',15,tick===10?green:pale,600,'middle')
    rect(x(tick)-.6,229,tick===0?2:1,488,tick===10?green:tick===0?grey:line)
  }
  points.forEach(({task,lo,hi,saved,decode},i)=>{
    const y=244+i*30.5
    label(40,y+6,names[i]+(i%2?' *':''),17)
    if(!bf)rect(x(lo),y-1.6,x(hi)-x(lo),3.2,'#c6d3dd')
    dot(x(saved),y,6.3,saved>0?green:amber)
    label(986,y+6,fmt(saved),17,saved>0?green:amber,600,'end')
    label(1158,y+6,fmt(decode),17,ink,400,'end')
  })
  rect(40,734,1120,1,line)
  for(const [i,[title,m]] of [[rival,b],[test,a]].entries()){
    const y=770+i*32
    label(40,y,title,18,ink,700)
    label(249,y,Math.round(m.first)+' ms to first text',18)
    label(535,y,m.decode.toFixed(2)+' tok/s after first text',18)
    label(886,y,(m.ms/1000).toFixed(2)+' s per response',18)
  }
  label(40,847,'* Follow-up with history. Times are medians. Decode pools generated tokens after first text. All requests used the same 64-token cap.',16,pale)
  label(40,878,bf?'One run per chat. The engine order reverses halfway. BF16 uses ordinary decoding on both sides.':'Dots show each chat’s median of three paired runs. Lines span the full range. The green vertical line marks 10% less time.',16,pale)
  label(40,909,s.exact+' of '+a.n+' pairs returned identical text. OpenAssistant OASST1 validation split. Greedy streaming with prefix caching disabled.',16,pale)
  write(tag==='bf'?'max':'chats')
}
for(const chart of process.argv.slice(3))if(chart==='profile')operators();else chats(chart)
