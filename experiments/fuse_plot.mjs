import {readFileSync,writeFileSync} from 'node:fs'
const dir=process.argv[2],load=f=>JSON.parse(readFileSync(dir+'/'+f+'.json'))
const ink='#142b40',muted='#54697b',teal='#087662',rust='#ae452c',blue='#4765b3',grid='#d6e1e9'
const pct=n=>(n>0?'+':n<0?'−':'')+Math.abs(n).toFixed(1)+'%'
const names=['Guitar','Snake game','Ethics','Vectors','Dyson sphere','Eulogy','Home heating','Chaos theory','Electric circuit','Inventions','Human biology','Travel']
function draw(file,tag,title,sub,legend,rows,notes){
  const stage=file==='stages',chats=file!=='kernels',goal=file==='q4-chats'
  const bottom=253+rows.length*38,h=bottom+48+notes.length*32
  let s='<svg xmlns="http://www.w3.org/2000/svg" width="1240" height="'+h+'"><rect width="100%" height="100%" fill="white"/><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  function label(x,y,t,size=17,c=ink,bold=false,anchor='start'){
    s+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+c+'" font-weight="'+(bold?700:400)+'" text-anchor="'+anchor+'">'+t+'</text>\n'
  }
  function line(x,y,w,z,c=grid,stroke=1){
    s+='<path d="M'+x+' '+y+'L'+w+' '+z+'" stroke="'+c+'" stroke-width="'+stroke+'"/>\n'
  }
  function dot(x,y,c){s+='<circle cx="'+x+'" cy="'+y+'" r="6" fill="'+c+'"/>\n'}
  label(42,40,'QWEN3.5-4B    /    APPLE M4    /    '+tag,16,teal,true)
  label(42,92,title,34,ink,true)
  label(42,130,sub,19,muted)
  line(42,153,1197,153)
  dot(49,184,blue);label(65,190,legend[0])
  dot(365,184,teal);label(381,190,legend[1])
  label(1197,190,'Positive values mean less time',17,muted,false,'end')
  const all=rows.flatMap(r=>r.slice(1,3)).filter(Number.isFinite)
  const step=[5,10,20,25,50,100,200,500].find(n=>Math.max(...all,goal?10:0)-Math.min(...all,0)<=n*6)
  const lo=Math.min(-step,Math.floor(Math.min(...all)/step)*step)
  const hi=Math.max(goal?10:step,Math.ceil(Math.max(...all)/step)*step)
  const x=n=>345+642*(n-lo)/(hi-lo)
  for(let n=lo;n<=hi;n+=step){
    const color=n===0?muted:goal&&n===10?teal:grid
    line(x(n),239,x(n),bottom,color,n===0?2:1)
    label(x(n),226,n+(stage?' ms':'%'),16,n===10&&goal?teal:muted,true,'middle')
  }
  if(goal&&10%step)line(x(10),239,x(10),bottom,teal,2)
  label(42,226,chats?'Topic · language':'Trial',16,muted,true)
  label(1197,226,stage?'Net saved':chats?'Two-order mean':'Screen / repeat',16,muted,true,'end')
  rows.forEach(([name,a,b],i)=>{
    const y=259+38*i
    label(42,y+6,name,17)
    if(stage){
      line(x(0),y-5,x(a),y-5,blue,4);dot(x(a),y-5,blue)
      line(x(0),y+6,x(b),y+6,teal,4);dot(x(b),y+6,teal)
    }else{
      if(b!=null){line(x(a),y,x(b),y,'#b0c1cc',3);dot(x(b),y,teal)}
      dot(x(a),y,blue)
    }
    const v=stage?a+b:chats?(a+b)/2:b??a
    label(1197,y+6,stage?(v>0?'+':'')+Math.round(v)+' ms':chats?pct(v):pct(a)+'  /  '+(b==null?'—':pct(b)),17,v>0?teal:rust,true,'end')
  })
  line(42,bottom+6,1197,bottom+6)
  notes.forEach((t,i)=>label(42,bottom+43+i*32,t,17,i?muted:ink,!i))
  if(/NaN|undefined|Infinity/.test(s))throw Error('Invalid chart')
  writeFileSync(dir+'/'+file+'.svg',s+'</g></svg>\n')
}
function kernels(){
  const pick=load('confirm').results
  const rows=['recurrent','ffn'].flatMap(f=>load(f).results).map(r=>[r.trial,r.saved,pick.find(p=>p.code===r.code)?.saved])
  draw('kernels','Q4_K_M   /   ORDINARY DECODE','Recurrent output and FFN fusion trials',
    'Median time saved in each operator group against the prior Q5_K build. Each split uses 40 matched token positions.',
    ['Screen · explain and edit','Repeat · extract and configure'],rows,[
    'Each family sends its best screen result to the repeat. A dash means that trial stopped after screening.',
    'Synchronized groups include adjacent work. Request latency is measured independently on new conversations.'])
}
function chats(file){
  const bf=file==='bf',q=load(file),source=load('sources').sources
  const {byChat,summary:s}=q.comparisons[0]
  const rows=byChat.map((r,i)=>[names[i]+' · '+source[r.task].lang.toUpperCase()+(i%2?' *':''),r.controlFirst,r.candidateFirst])
  const labels=bf?['MAX','Native BF16']:['Stock','Native','Previous Q5_K','Candidate']
  const summary=bf?pct(s.order[0])+' median saved with MAX first   /   '+pct(s.order[1])+' with native first':
    pct(s.saved)+' median saved   /   '+s.wins+' of 24 wins'
  const notes=q.metrics.map((m,i)=>labels[i]+'   /   '+Math.round(m.first)+' ms to first text   /   '+m.decode.toFixed(2)+' tok/s decode   /   '+(m.ms/1e3).toFixed(2)+' s per request   /   '+m.total.toFixed(1)+' s total')
  draw(file+'-chats',bf?'BF16   /   CONTROL':'Q4_K_M   /   TWO ORDERS',bf?'Native BF16 vs Modular MAX':'Mojo GPU candidate vs stock llama.cpp',
    summary+'   /   '+s.both+' of 12 faster in both orders   /   '+s.exact+' of 24 pairs with matching text',
    bf?['MAX first','Native first']:['Stock first','Candidate first'],rows,notes.concat([
      '* Follow-up. OpenAssistant validation, greedy, 64-token limit. Median client times and pooled decode rates.',
      bf?'Separate BF16 models. First block overlapped compilation and high system load. No Q4 kernels here.':
      'The green line marks 10% time saved. Each chat has equal weight. Uncertainty is reported in the study.']))
}
function stages(){
  const rows=readFileSync(dir+'/q4-requests.jsonl','utf8').trim().split('\n').map(JSON.parse)
  const source=load('sources').sources
  const times=Object.keys(source).map((task,i)=>{
    const mean=(arm,key)=>rows.filter(r=>r.task===task&&r.arm===arm).reduce((s,r)=>s+r[key],0)/2
    const saved=k=>mean('stock-q4',k)-mean('mojo-q4',k)
    const first=saved('ttft_ms')
    return [names[i]+' · '+source[task].lang.toUpperCase()+(i%2?' *':''),first,saved('ms')-first]
  })
  const total=i=>2*times.reduce((s,r)=>s+r[i],0)/1000
  const sec=n=>(n>0?'+':'')+n.toFixed(2)+' s'
  draw('stages','Q4_K_M   /   CLIENT LATENCY','Where the chat time went',
    'Time saved by the Mojo candidate vs stock llama.cpp. Each row averages both orders in milliseconds.',
    ['Until first text','Rest of response'],times,[
      'All 24 requests combined    /    '+sec(total(1))+' until first text    /    '+sec(total(2))+' after    /    '+sec(total(1)+total(2))+' saved',
      '* Follow-up. Every response reached 64 tokens. Net savings add the two stages before rounding.'])
}
for(const f of process.argv.slice(3))if(f==='kernels')kernels();else if(f==='stages')stages();else chats(f)
