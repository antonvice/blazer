import {readFileSync,writeFileSync} from 'node:fs'
const dir=process.argv[2]
const load=f=>JSON.parse(readFileSync(dir+'/'+f+'.json'))
const ink='#142b40',muted='#566b7c',metal='#4765b3',win='#00735e',loss='#b04422',grid='#d9e3ea'
const change=n=>(n<0?'−':n>0?'+':'')+Math.abs(n).toFixed(Math.abs(n)<0.05?2:1)+'%'
let svg
function rect(x,y,w,h,c){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>\n'
}
function dot(x,y,c,r=6){
  svg+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>\n'
}
function label(x,y,t,size=18,c=ink,bold=false,anchor='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-weight="'+(bold?700:400)+'" fill="'+c+'" font-size="'+size+'" text-anchor="'+anchor+'">'+t+'</text>\n'
}
function start(h,tag,title,sub){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  rect(0,0,1200,h,'white')
  label(40,42,'QWEN3.5-4B   /   APPLE M4   /   '+tag,16,win,true)
  label(40,96,title,35,ink,true)
  label(40,136,sub,19,muted)
  rect(40,158,1120,1,grid)
}
function end(file){
  if(/undefined|NaN|Infinity/.test(svg))throw Error('Invalid coordinates')
  writeFileSync(dir+'/'+file+'.svg',svg+'</g></svg>\n')
}
function kernels(){
  const first=load('screen').groups,second=load('confirmation').groups
  const data=load('isolate').overall
  const profile=load('profile').profile
  const names=['FFN down · Q4_K','FFN down · Q6_K','Recurrent output · Q5_K','Recurrent input · Q5_K','Gate and controls · Q4_K','State update','FFN gate and up · Q4_K']
  start(749,'Q4_K_M   /   OPERATOR GROUPS','Which Mojo speedups held up on different prompts?',
    'Median time saved over the native Metal path. Each comparison uses 72 paired decode positions.')
  const x=n=>540+26*n
  label(40,207,'Group',17,muted,true)
  label(320,207,'Share¹',16,muted,true,'end')
  label(1104,207,'Repeat',17,muted,true,'end')
  for(const n of [-5,0,5,10,15]){
    rect(x(n),225,n===0?2:1,374,n===0?muted:grid)
    label(x(n),207,n+'%',16,muted,false,'middle')
  }
  for(const [i,j] of [3,5,2,1,4,0,6].entries()){
    const y=253+i*53
    const v=first[j].best.saved,b=second[j].best.saved
    label(40,y+6,names[j],17,j===3?win:ink,j===3)
    label(320,y+6,profile.find(p=>p.name===first[j].name).pct.toFixed(1)+'%',17,muted,false,'end')
    rect(x(Math.min(v,b)),y-1.5,Math.abs(v-b)*26,3,'#b8c9d3')
    dot(x(v),y,metal,6)
    dot(x(b),y,b>0?win:loss,7)
    label(1104,y+6,change(b),19,b>0?win:loss,true,'end')
  }
  dot(46,617,metal);label(60,623,'Screen',16)
  dot(164,617,win);label(178,623,'Repeat · faster',16)
  dot(341,617,loss);label(355,623,'Repeat · slower',16)
  rect(40,644,1120,1,grid)
  label(40,681,'Only Q5_K input changed',20,ink,true)
  label(343,681,change(data.saved)+' over 96 pairs   /   '+data.wins+' wins   /   '+data.ms.map(x=>x.toFixed(2)+' ms').join(' → '),20,ink)
  label(40,722,'¹ Share of synchronized decode time. Boundaries include adjacent operations and add overhead. Positive values mean less time.',16,muted)
  end('operators')
}
const topics=['AI forecast','PC assembly','Walks in France','ML libraries','Romeo essay','Asking for help','PyGame demo','Image upscaling','Planet table','Steel properties','Film photography','Memoir','Teaching a cat','Oceans','Calculus','1950s culture']
const freshTopics=['Learning a language','Variance','Monologue','Friendship','Polar bears','Quantum mechanics','Mayonnaise','Hiking trail']
function chats(file){
  const bf=file==='max',fresh=file==='fresh',two=bf||fresh
  const q=load({chats:'q4-summary',max:'bf-repeat',fresh:'fresh'}[file])
  const {byChat:data,summary:s}=two?q:q.comparisons[0]
  const bars=data.map(r=>{
    if(bf)return [r.maxFirst,r.nativeFirst]
    if(fresh)return [true,false].map(first=>q.pairs.find(p=>p.task===r.task&&p.stockFirst===first).saved)
    return [r.lo,r.hi,r.saved]
  })
  const span=10*Math.ceil(Math.max(16,...bars.flat().map(Math.abs))/10)
  const x=v=>590+350*v/span
  const m=bf?q.pooled:fresh?q.metrics:[q.metrics['stock-q4'],q.metrics['native-q4'],q.metrics['mojo-q4']]
  const engines=bf?['MAX','Native']:fresh?['Stock','Mojo']:['Stock','Native','Mojo']
  const tag=(bf?'BF16':'Q4_K_M')+'   /   '+(two?'TWO':'THREE')+' RUN ORDERS'
  const title=bf?'Native BF16 vs MAX with the order reversed':fresh?'Eight new chats with the Mojo server vs stock llama.cpp':'Q5_K recurrent input vs stock llama.cpp'
  const sub=two?change(s.saved)+' median time saved   /   '+s.both+' of '+data.length+' faster in both orders   /   '+s.exact+' of '+2*data.length+' pairs returned identical text':
    change(s.saved)+' median time saved   /   '+s.chats.wins+' of 16 faster   /   '+s.chats.ten+' of 16 reached 10%   /   '+s.exact+' of 48 pairs returned identical text'
  const h=Math.round(30.4*data.length)
  start(h+474,tag,title,sub)
  if(two){
    dot(46,191,metal);label(62,197,engines[0]+' first',17)
    dot(210,191,win);label(226,197,engines[1]+' first',17)
    label(1158,197,bf?'Same prompts, reversed order. No Q5_K kernel in this test.':'The green line marks the 10% goal. All requests included.',17,muted,false,'end')
  }else{
    label(40,197,'Dots show the median of three pairs. Lines span all three. The green line marks the 10% goal.',17,muted)
  }
  label(40,236,'Chat topic',16,muted,true)
  label(1156,236,two?'Mean saved':'Median saved',16,muted,true,'end')
  for(const n of new Set([-span,-span/2,0,10,span/2,span])){
    label(x(n),236,n+'%',16,n===10?win:muted,true,'middle')
    rect(x(n)-.6,253,n===0?2:1,h,n===10?win:n===0?muted:grid)
  }
  data.forEach((r,i)=>{
    const [a,b,v]=bars[i],y=267+30.4*i
    label(40,y+6,(fresh?freshTopics:topics)[i]+(i%2?' *':''),17)
    rect(x(Math.min(a,b)),y-1.7,Math.abs(x(a)-x(b)),3.4,'#bcced9')
    if(two){dot(x(a),y,metal);dot(x(b),y,win)}
    else dot(x(v),y,v>0?win:loss,6.5)
    label(1156,y+6,change(r.saved),18,r.saved>0?win:loss,true,'end')
  })
  rect(40,h+268,1120,1,grid)
  m.forEach((r,i)=>{
    const y=h+306+32*i
    label(40,y,engines[i],18,ink,true)
    label(209,y,Math.round(r.first)+' ms to first text',18)
    label(500,y,r.decode.toFixed(2)+' tok/s decode',18)
    label(754,y,(r.ms/1000).toFixed(2)+' s per request',18)
    label(1156,y,(r.seconds??r.totalSec).toFixed(2)+' s total',18,ink,false,'end')
  })
  label(40,h+411,'* Follow-up with history. OpenAssistant validation chats. Greedy streaming, '+(fresh?128:64)+'-token cap, no prefix reuse.',16,muted)
  label(40,h+442,'Positive values indicate shorter requests. Engine times are medians. Decode rates pool tokens after first text.',16,muted)
  end(file)
}
for(const figure of process.argv.slice(3))if(figure==='operators')kernels();else chats(figure)
