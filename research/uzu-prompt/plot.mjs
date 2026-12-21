import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
const file=name=>fileURLToPath(new URL(name,import.meta.url))
const read=name=>readFileSync(file(name),'utf8')
const s=JSON.parse(read('stats.json'))
const ink='#122d43',gray='#49677a',grid='#dce5eb',teal='#087c70',blue='#4569b4',orange='#b74b24'
let out
function label(x,y,str,size=17,color=ink,anchor='start',bold=false){
  out+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" text-anchor="'+anchor+'" font-weight="'+(bold?700:400)+'">'+str+'</text>'
}
function line(x,y,z,w,c=grid,width=1){
  out+='<path d="M'+x+','+y+' L'+z+','+w+'" stroke="'+c+'" stroke-width="'+width+'" stroke-linecap="round"/>'
}
function dot(x,y,c,r=6){
  out+='<circle cx="'+x+'" cy="'+y+'" fill="'+c+'" r="'+r+'"/>'
}
function begin(tag,title,detail,h){
  out='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'" viewBox="0 0 1200 '+h+'"><rect width="100%" height="100%" fill="#fbfcfd"/><g font-family="Helvetica Neue,Arial,sans-serif">'
  label(46,40,'M4    /    MIRAI QWEN3.5-4B-S    /    '+tag,15,teal,'start',true)
  label(46,86,title,34,ink,'start',true)
  label(46,120,detail,19,gray)
}
function end(name){
  writeFileSync(file(name+'.svg'),out+'</g></svg>')
  execFileSync('rsvg-convert',['-o',file(name+'.png'),file(name+'.svg')])
}
const seconds=ms=>(ms/1000).toFixed(2)
const pct=num=>(num>0?'+':'')+num.toFixed(1)+'%'
const names={snake:'C game',chemistry:'Chemistry',vector:'Vectors',eulogy:'Eulogy',chaos:'Chaos theory',travel:'Train travel'}
begin('MULTI-TURN','How much faster is the next reply?',
  'Same worker and transcript, with and without prefix reuse. Two runs per conversation, with the order reversed.',664)
label(46,166,'Conversation',16,gray)
label(213,166,'Reused / input',16,gray)
label(382,166,'Time to first token',16,gray)
dot(934,161,blue)
label(947,166,'Fresh',16,blue)
dot(1048,161,teal)
label(1061,166,'Session',16,teal)
const x=ms=>382+ms*0.131
for(let i=0;i<=4;i++){
  line(x(i*1000),185,x(i*1000),551)
  label(x(i*1000),576,i+'s',15,gray,'middle')
}
s.byChat.sort((a,b)=>b.n-a.n).forEach(({key,n,reused,cold,warm},i)=>{
  const y=211+63*i
  if(i===4)line(46,y-33,1154,y-33)
  label(46,y+6,names[key],19,ink,'start',true)
  label(214,y+6,reused+' / '+n,18,reused?teal:orange)
  line(x(warm),y+4,x(cold),y-4,'#bbccd6',5)
  dot(x(cold),y-4,blue,7)
  dot(x(warm),y+4,teal,7)
  label(994,y+6,seconds(cold)+' s',18,blue,'end')
  label(1129,y+6,seconds(warm)+' s',18,teal,'end',true)
})
label(46,617,'8 of 12 follow-ups reused state. The other four crossed a rounding boundary and ran the full prompt.',18,ink,'start',true)
label(46,643,'Times are medians in seconds. The cached state comes from a prior turn. All 12 pairs matched through eight generated tokens.',16,gray)
end('followup')
// Paired savings on every request. Server clocks have different boundaries.
const data=read('chats.jsonl').trim().split('\n').map(JSON.parse)
const chats=Object.values(Object.groupBy(data,r=>r.index)).map(g=>Object.fromEntries(g.map(r=>[r.arm,r]))).sort((a,b)=>a.lab.input-b.lab.input)
begin('SINGLE-TURN','Did layered prefill win on its own?',
  '30 previously tested OpenAssistant chats in order of input length. Each dot is one paired timing. Higher is better.',800)
const max=Math.max(...chats.flatMap(g=>['prior','uzu'].flatMap(a=>['ttft','ms'].map(k=>Math.abs(100-100*g.lab[k]/g[a][k])))))
const radius=Math.max(50,Math.ceil(max/25)*25)
for(const [j,k] of ['ttft','ms'].entries()){
  const top=225+j*294
  label(48,top-53,j?'Complete HTTP request  ·  8-token cap':'Backend time to first token',21,ink,'start',true)
  for(const [i,a] of ['prior','uzu'].entries()){
    const r=s.chats[a+'-lab'][k]
    dot(583+i*305,top-58,i?teal:blue)
    label(597+i*305,top-52,(i?'vs Uzu  ':'vs prior  ')+pct(r.saved)+'   ·   '+r.wins+'/30 wins',17,i?teal:blue)
  }
  const yy=v=>top+82-v*95/radius
  for(const v of [-radius,-radius/2,0,radius/2,radius]){
    line(105,yy(v),1145,yy(v),v?grid:'#738998',v?1:1.5)
    label(95,yy(v)+5,(v>0?'+':'')+v+'%',14,gray,'end')
  }
  chats.forEach(({prior,lab,uzu},i)=>{
    let xx=122+i*34.7
    const y=a=>yy(100*(1-lab[k]/a[k]))
    line(xx-4,y(prior),xx+4,y(uzu),'#adbfca',2)
    dot(xx-4,y(prior),blue,5)
    dot(xx+4,y(uzu),teal,5)
    if(j)label(xx,top+209,lab.input,13,gray,'middle')
  })
}
label(48,760,'Input tokens',15,gray)
label(210,760,'Legends show median paired time saved and wins. Uzu’s HTTP overhead is included only in the lower panel.',16,gray)
end('requests')

const tests=[
  ['Two on-chip buffers',s.screen['old-double']],
  ['Metal 4 with two buffers',s.screen['old-metal4']],
  ['Half unpack with two buffers',s.screen['old-half']],
  ['Layered, no splitting',s.tile['chunk-layer']],
  ['Layered, selective splits',s.tile['chunk-split']],
  ['32-bit indexes vs layered',s.ab['layer-u32']],
  ['Metal 4, same kernel',s.dispatch]
]
begin('KERNEL SCREEN','What survived the first tests?',
  'Percent of time saved at the median. Left is slower. Lines show 95% bootstrap intervals grouped by test input.',728)
let range=Math.ceil(Math.max(...tests.flatMap(([,g])=>[...g.ms.ci,...g.ttft.ci].map(Math.abs)))/10)*10
const pos=p=>680+p*310/range
dot(54,159,blue)
label(69,165,'First token',17,blue)
dot(201,159,teal)
label(216,165,'Full request',17,teal)
for(const v of [-range,-range/2,0,range/2,range]){
  line(pos(v),205,pos(v),628,v?grid:'#7f909e',v?1:1.7)
  label(pos(v),191,(v>0?'+':'')+v+'%',15,gray,'middle')
}
for(const [i,[name,g]] of tests.entries()){
  const y=236+i*60
  label(46,y+5,name,18,ink,'start',true)
  for(const [j,t] of [g.ttft,g.ms].entries()){
    const c=j?teal:blue,h=y-9+18*j
    line(pos(t.ci[0]),h,pos(t.ci[1]),h,c,2)
    dot(pos(t.saved),h,c)
    label(1100,h+5,pct(t.saved),16,c,'end')
  }
}
label(46,663,'Paired requests per test    /    Two buffers 20     ·     Layer scheduling 42     ·     Index width 28     ·     Metal 4 retest 24',17,ink)
label(46,694,'Different screens used different controls and output caps. All tests ran on one M4. See the report for individual protocols.',16,gray)
end('kernels')
