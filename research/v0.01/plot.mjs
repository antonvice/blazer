import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
const file=f=>fileURLToPath(new URL(f,import.meta.url)),read=f=>readFileSync(file(f),'utf8')
const s=JSON.parse(read('stats.json')),a=s.metrics,ans=JSON.parse(read('answers.json'))
const requests=read('measure.jsonl').trim().split('\n').map(JSON.parse).filter(t=>t.kind==='full')
const ink='#142c40',soft='#506477',rule='#d2dee7',teal='#00715e',blue='#3856a5',red='#ac4428'
const arms=Object.keys(a)
const label={ours:'Ours · Mojo',uzu:'Uzu 0.7.5',mlx2:'MLX-LM',mlx4:'MLX-LM',q2:'llama.cpp',q4:'llama.cpp'}
const quant={ours:'Mirai 4B-S',uzu:'Mirai 4B-S',mlx2:'2-bit · g64',mlx4:'4-bit · g64',q2:'Q2_K',q4:'Q4_K_M'}
const col=k=>k==='ours'?teal:k==='uzu'?blue:'#536d82'
const pct=(v,n=1)=>(v>0?'+':'')+v.toFixed(n)+'%'
const esc=t=>String(t).replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;')
let svg
function box(x,y,w,h,color,r=0){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+color+'"/>'
}
function dot(x,y,r,c){svg+='<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'"/>'}
function txt(x,y,v,n=17,c=ink,w=500,b='start'){
  svg+='<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+n+'" font-weight="'+w+'" text-anchor="'+b+'">'+esc(v)+'</text>'
}
function line(x,y,x2,y2,color=rule,w=1,dash=''){
  svg+='<path d="M'+x+','+y+' L'+x2+','+y2+'" stroke="'+color+'" stroke-width="'+w+'" stroke-dasharray="'+dash+'"/>'
}
function start(section,title,desc,h){
  svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1320 '+h+'" width="1320" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">'
  box(0,0,1320,h,'#fcfdfd')
  txt(43,41,'v0.01    /    APPLE M4    /    32 GiB    /    '+section,16,teal,700)
  txt(1275,41,'30 CHATS     •     BATCH 1     •     128 TOKEN CAP',15,soft,600,'end')
  txt(42,91,title,36,ink,700)
  txt(44,126,desc,19,soft)
}
function end(name){
  writeFileSync(file(name+'.svg'),svg+'</g></svg>\n')
  execFileSync('rsvg-convert',['-o',file(name+'.png'),file(name+'.svg')])
}
const y=i=>237+72*i+(i>1?54:0)
function names(k,i){
  txt(45,y(i),label[k],20,col(k),700)
  txt(45,y(i)+23,quant[k],16,soft)
}
function divider(){
  line(44,352,1276,352)
  txt(45,382,'OTHER QUANTIZATIONS    /    DIFFERENT WEIGHTS',15,soft,700)
}
start('INFERENCE','Qwen3.5-4B on four local engines',
  'Warm medians, one engine at a time. Only the first two rows use the same weights. Low Power Mode was on.',814)
const metrics=[
 ['tps','Decode ↑','tokens/s',n=>n.toFixed(2)],
 ['ttft','First token ↓','ms · backend',Math.round],
 ['ms','Full reply ↓','seconds · HTTP',n=>(n/1000).toFixed(2)],
 ['rss','RSS ↓','GB · process',n=>n.toFixed(2)],
 ['full','At cap','out of 30',n=>n+'/30'],
 ['checks','Checks','out of 12',n=>n+'/12']]
for(const [j,[k,title,unit,fmt]] of metrics.entries()){
  const x=235+j*180,top=Math.max(...arms.map(arm=>a[arm][k]))
  txt(x,171,title,19,ink,700);txt(x,194,unit,16,soft)
  for(const [i,arm] of arms.entries()){
    if(!j)names(arm,i)
    const val=a[arm][k]
    txt(x,y(i)+2,fmt(val),22,col(arm),700)
    box(x,y(i)+15,134,7,'#dee7eb',3)
    box(x,y(i)+15,134*val/top,7,col(arm),3)
  }
}
divider()
line(44,698,1276,698)
txt(44,731,'Decode uses elapsed time after the backend first-token clock. A shorter answer can reduce full-reply time.',18,ink)
txt(44,761,'RSS is resident memory and excludes the benchmark driver. Each engine answered 12 simple exact-answer checks separately.',17,soft)
txt(44,789,'Checks measure a few literal answers and formatting. They do not establish general model quality.',17,soft)
end('overview')

const g=s.deltas.saved
start('SAME MIRAI WEIGHTS','Did we finish sooner than Uzu?',
  'Each bar compares one complete HTTP request. Above zero means we finished sooner. The dashed line marks 10% saved.',741)
for(const [i,[k,v]] of [['Median time saved',pct(g.median,2)],['Faster replies',g.wins+'/30'],['Saved at least 10%',g.ten+'/30'],['95% block interval',g.byBlock.map(t=>pct(t,2)).join(' to ')]].entries()){
  txt(45+305*i,176,k,17,soft,600)
  txt(45+305*i,213,v,26,ink,700)
}
const step=Math.max(5,5*Math.ceil((Math.max(10,...s.paired.map(p=>p.saved))-Math.min(0,...s.paired.map(p=>p.saved)))/35))
const hi=Math.ceil(Math.max(10,...s.paired.map(p=>p.saved))/step)*step
const lo=Math.floor(Math.min(0,...s.paired.map(p=>p.saved))/step)*step
const axis=v=>262+296*(hi-v)/(hi-lo)
for(let v=lo;v<=hi;v+=step){
  txt(87,axis(v)+5,v+'%',16,soft,500,'end')
  line(100,axis(v),1270,axis(v),v?rule:soft,v?1:2)
}
for(const [i,p] of s.paired.entries()){
  const x=111+i*39,v=p.saved
  box(x,axis(Math.max(v,0)),25,Math.max(1,Math.abs(axis(v)-axis(0))),v>=0?teal:red,2)
  if(i%5===2)txt(x+12,595,'Block '+(p.block+1),17,soft,600,'middle')
  if(i%5===4&&i<29)line(x+32,247,x+32,600)
}
line(100,axis(10),1270,axis(10),ink,2,'6,5')
line(44,620,1276,620)
txt(44,655,'The 95% interval by question is '+g.ci.map(t=>pct(t)).join(' to ')+'. The block interval keeps questions from the same launch together.',18,ink)
txt(44,686,s.sameText+'/30 responses matched Uzu byte for byte. '+s.trim+'/30 matched after removing trailing whitespace.',18,soft)
txt(44,715,'Both engines used Mirai Qwen3.5-4B-S. The six blocks rotated which engine ran first.',17,soft)
end('paired')

start('FIRST TOKEN','First-token time and HTTP delivery',
  'Dots are medians. Lines span the 10th to 90th percentile of 30 questions. The two clocks come from separate requests.',818)
const timeChart=[['ttft','Backend first-token time'],['probe','One-token HTTP round trip']]
const ranges=timeChart.map(([k])=>arms.map(key=>{
  const t=requests.filter(r=>r.arm===key)
  const values=(k==='ttft'?t:probesFor(key)).map(v=>k==='ttft'?v.ttft:v.ms).sort((u,v)=>u-v)
  return [values[2],a[key][k],values[26]]
}))
function probesFor(arm){
  return read('measure.jsonl').trim().split('\n').map(JSON.parse).filter(t=>t.kind==='probe'&&t.arm===arm)
}
const max=200*Math.ceil(Math.max(...ranges.flat(2))/200)
for(const [j,[,title]] of timeChart.entries()){
  const x=233+j*536,f=t=>x+t/max*385
  txt(x,171,title,19,ink,700)
  for(const v of [0,max/2,max]){
    txt(f(v),196,v+' ms',14,soft,500,v?'middle':'start')
    line(f(v),204,f(v),341);line(f(v),399,f(v),683)
  }
  for(const [i,[l,m,h]] of ranges[j].entries()){
    const r=arms[i],c=col(r),yy=y(i)+5
    if(!j)names(r,i)
    line(f(l),yy,f(h),yy,c,4)
    dot(f(m),yy,9,c)
    txt(x+498,yy+6,Math.round(m)+' ms',18,c,700,'end')
  }
}
divider()
line(44,698,1276,698)
txt(44,731,'Backend clocks differ. Uzu logs rounded TTFT, llama.cpp reports prompt time and the other workers time the first generated token.',17,ink)
txt(44,761,'The round trip includes serving and serialization. Neither measurement tracks when text appears on screen.',17,soft)
txt(44,789,'Smaller values are better in both panels. Each request started without a reused prompt.',17,soft)
end('latency')

start('ANSWER CHECKS','Did the output match the requested answer?',
  '12 short tasks per configuration, scored separately from the 30 timed chats. Only outer whitespace is ignored.',803)
const namesOfTasks=['Addition','Country code','Multiplication','Extract ID','Sort','Spanish','ISO date','Subtraction','Capital','Prime','Retrieve key','Sequence']
for(const [i,k] of arms.entries()){
  const x=380+i*157
  txt(x,185,label[k],19,col(k),700,'middle')
  txt(x,209,quant[k],16,soft,500,'middle')
  for(const [j,t] of ans.entries()){
    const yy=226+j*35
    if(!i){
      txt(45,yy+22,namesOfTasks[j],17,ink,600)
      txt(287,yy+22,t.expected,16,soft,500,'end')
    }
    const pass=t.responses[k].trim()===t.expected
    box(x-72,yy,144,30,pass?'#d4eee6':'#ffe2d9',4)
    txt(x,yy+21,pass?'Pass':'Miss',16,pass?teal:red,600,'middle')
  }
  txt(x,684,a[k].checks+'/12',22,col(k),700,'middle')
}
txt(45,209,'Task',16,soft);txt(287,209,'Expected',16,soft,500,'end')
line(44,711,1276,711)
txt(44,745,'A correct explanation with extra text can miss the format. A correct literal answer can be a lucky guess.',18,ink)
txt(44,776,'These are spot checks of these files. They cannot rank overall reasoning, language quality or model reliability.',17,soft)
end('checks')

start('MEMORY','Two different measures of memory',
  'Median model process size after a reply, in decimal GB. macOS reports a physical footprint and a resident set size (RSS).',818)
const mem=[['gb','Physical footprint',teal],['rss','Resident set size',blue]]
for(const [i,k] of arms.entries()){
  names(k,i)
  for(const [j,[key,title,c]] of mem.entries()){
    const x=235+530*j,yy=y(i),v=a[k][key]
    if(!i)txt(x,181,title,20,c,700)
    box(x,yy-8,370,22,'#e8edef',3)
    box(x,yy-8,370*v/3.25,22,c,3)
    txt(x+470,yy+10,v.toFixed(2)+' GB',19,ink,650,'end')
  }
}
divider()
line(44,698,1276,698)
txt(44,731,'The two measures count mapped and shared pages differently. The GGUF files are much larger than their footprint values.',17,ink)
txt(44,761,'A lower footprint alone does not establish the same reduction in total RAM use. The Node benchmark driver is excluded.',17,soft)
txt(44,790,'Neither counter measures peak unified memory, bandwidth or energy.',17,soft)
end('memory')

start('FULL REQUESTS','How often was our Mirai run quicker?',
 'Median time saved across paired replies. Bars span 95% bootstrap intervals by launch block. Right of zero means less time.',670)
const sx=n=>660+7.25*n
for(let v=-30;v<=40;v+=10){
  line(sx(v),196,sx(v),502,v===0?ink:rule,v===0?1.7:1)
  txt(sx(v),181,v+'%',16,soft,500,'middle')
}
txt(45,182,'Compared with',16,soft,600)
txt(1110,182,'Saved',16,soft,600,'end')
txt(1270,182,'Faster replies',16,soft,600,'end')
for(const [j,k] of ['uzu','mlx4','q4','mlx2'].entries()){
  const v=k==='uzu'?g:s.other[k],yy=231+78*j,c=k==='uzu'?teal:v.median<0?red:blue
  txt(45,yy+7,label[k]+'  ·  '+quant[k],20,ink,600)
  line(sx(v.byBlock[0]),yy,sx(v.byBlock[1]),yy,c,5)
  dot(sx(v.median),yy,9,c)
  txt(1110,yy+7,pct(v.median,2),20,c,700,'end')
  txt(1270,yy+7,v.wins+'/30',20,c,700,'end')
}
line(44,527,1276,527)
txt(44,563,'Only the Uzu row isolates the same Mirai weights. The remaining rows compare different engine and weight combinations.',18,ink)
txt(44,598,'All rows here returned 128 tokens per chat. The Q2_K run stopped early on 14 chats and is shown in the overview.',17,soft)
txt(44,630,'The fast MLX 2-bit conversion missed all 12 answer checks. Both 4-bit alternatives passed all 12.',17,soft)
end('matchups')

// The offline copy embeds the figures, raw CSV and literal answers.
const embed=(f,mime)=>'data:'+mime+';base64,'+readFileSync(file(f)).toString('base64')
const chart=(f,alt)=>'<img src="'+embed(f+'.svg','image/svg+xml')+'" alt="'+alt+'">'
const row=(cells,tag='td')=>'<tr>'+cells.map(t=>'<'+tag+'>'+esc(t)+'</'+tag+'>').join('')+'</tr>'
const table=(headers,body)=>'<div class="scroll"><table><thead>'+row(headers,'th')+'</thead><tbody>'+body.map(r=>row(r)).join('')+'</tbody></table></div>'
const cards=[
  [g.wins+'/30','Earlier complete replies'],
  [pct(g.median,2),'Median time saved'],
  [pct(s.deltas.memory.median),'Less worker memory'],
  [g.ten+'/30','At least 10% saved']
]
const older=JSON.parse(read('../uzu-early/stats.json'))
const cap=ms=>ms===null?'—':(ms/1000).toFixed(2)+' s'
const html=`<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Qwen3.5-4B on Apple M4 · v0.01</title>
<style>
*{box-sizing:border-box}
body{color:#142c40;background:#eef3f4;font:17px/1.55 -apple-system,BlinkMacSystemFont,Arial,sans-serif;margin:0}
main{width:min(1190px,100%);margin:auto;background:#fcfdfd}
header,section,footer{padding:32px 4%}header{background:#112c40;color:white}
small{font-weight:650;letter-spacing:1.4px;color:#a4eace}
h1{font-size:clamp(26px,5vw,48px);line-height:1.15;margin:22px 0 12px}
h2{font-size:25px;line-height:1.3;margin:0 0 14px}
a{color:#006b5a}header a{color:#a4eace}p{max-width:88ch;margin:10px 0 18px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(185px,1fr));gap:18px;margin:30px 0 18px}
.grid div{border-top:1px solid #57717e;color:#d3e6ee;padding-top:10px;font-size:15px}
b{font-weight:680}.grid b{display:block;color:#fff;font-size:33px}
img{width:100%;height:auto;display:block}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid #d2dee7;text-align:right;padding:9px;white-space:nowrap}
td:first-child,th:first-child{text-align:left;font-weight:620}
summary{cursor:pointer;color:#006b5a;font-weight:630}
details{margin:16px 0}section,footer{border-top:1px solid #cddadd}footer{background:#e6eff2}
code{font-size:14px;overflow-wrap:anywhere}strong{color:#00715e}
@media print{body{background:#fff}main{width:100%}img,table,.grid{break-inside:avoid}section{break-before:page}header{print-color-adjust:exact}nav{display:none}}
</style>
<main>
<header>
<small>V0.01 &nbsp; / &nbsp; M4 &nbsp; / &nbsp; LOCAL INFERENCE</small>
<h1>Qwen3.5-4B on Apple silicon</h1>
<p>Our Mojo engine compared with stock Uzu 0.7.5 on identical Mirai 4B-S weights. Both ran the same 30 prompts on one 32 GiB M4.</p>
<div class="grid">${cards.map(([v,n])=>'<div><b>'+esc(v)+'</b>'+n+'</div>').join('')}</div>
<nav><a href="#engines">All four engines</a> &nbsp; / &nbsp; <a href="#pair">Paired results</a> &nbsp; / &nbsp; <a href="#latency">First token</a> &nbsp; / &nbsp; <a href="#quality">Answers</a> &nbsp; / &nbsp; <a href="#context">Longer replies</a></nav>
</header>
<div id="engines">${chart('overview','Median requests, decode, first token, memory and answer checks for six configurations')}</div>
<section>
<h2>How to read the comparison</h2>
<p>Only Uzu and our worker ran the same Mirai weights. The tested stock MLX-LM loader rejected Mirai’s configuration and the llama.cpp loader expected GGUF. The four additional rows show alternative quantizations of Qwen3.5-4B. Speed and answer differences can reflect both the software and the weights.</p>
<p>All runs were warm and greedy with one engine at a time. A 128-token cap permits short answers. The table distinguishes complete requests at any length from requests that returned all 128 tokens. P90 is the 90th percentile. TTFT means time to first token.</p>
${table(['Engine and weights','At cap','All · median','All · P90','128 only','128 only · tok/s','P90 TTFT'],arms.map(k=>[label[k]+' · '+quant[k],a[k].full+'/30',cap(a[k].ms),cap(a[k].p90),cap(a[k].fullMs),a[k].fullTps?.toFixed(2)??'—',Math.round(a[k].p90ttft)+' ms']))}
<p>Different requests can reach the cap in each row. For the full data, <a download="m4-v001-requests.csv" href="${embed('requests.csv','text/csv')}">download all 180 requests as CSV</a>.</p>
</section>
<div id="pair">${chart('matchups','Full reply savings against matching and alternative quantizations')}${chart('paired','Paired time saved for each of 30 questions versus stock Uzu')}</div>
<section id="latency">
<h2>Which clock matters?</h2>
<p>Time to the first token measures prompt processing and the start of generation. A one-token HTTP reply also includes delivery. On full replies, decode speed uses output intervals after the first token, including server overhead.</p>
${chart('latency','First-token time and one-token round trip, with percentile ranges')}
</section>
<section>
${chart('memory','Physical footprint and resident set size after each request')}
<p>Our worker showed a 47.24% lower median paired physical footprint than Uzu. Their resident sizes were close at 2.89 and 2.92 GB. The two counters cannot be used interchangeably.</p>
</section>
<section id="quality">
${chart('checks','Twelve exact-answer checks per model')}
<p>Both Mirai runs answered “France” when asked for the capital of France. Both 4-bit files answered “Paris”. The MLX 2-bit conversion produced two whitespace-only responses in the separate 30-chat speed test.</p>
<details><summary>Read the actual answers to all 12 checks</summary>
${ans.map((v,i)=>'<p><b>'+ (i+1)+'. '+esc(v.question)+'</b><br>Expected <code>'+esc(v.expected)+'</code></p>'+table(['Engine and weights','Answer'],arms.map(k=>[label[k]+' · '+quant[k],JSON.stringify(v.responses[k])]))).join('')}
</details>
</section>
<section id="context">
<h2>Earlier run with longer responses</h2>
<p>These results are separate. The earlier trial used the same questions with 128, 256 and 512-token caps. Its power setting was not recorded. The installed default uses one command buffer per decode step. The early-submission experiment remains optional.</p>
${table(['Earlier run','Decode','First token','Worker memory','Time saved vs Uzu'],['prior','lab','uzu'].map((k,i)=>[['Ours · one buffer','Ours · after layer 1','Uzu'][i],older.primary[k].tps.toFixed(2)+' tok/s',Math.round(older.primary[k].ttft)+' ms',(older.primary[k].footprint/1e9).toFixed(2)+' GB',[pct(older.priorVsUzu.paired,2),pct(older.primary.vs_uzu.ms.paired,2),'—'][i]]))}
${chart('../uzu-early/requests','Earlier mixed-length test with one buffer, early submission and Uzu')}
</section>
<footer>
<h2>Scope of v0.01</h2>
<p>One M4, one conversion, batch one, greedy text. The Mirai path has a combined 1,024-token limit. Run <code>./qwen mirai --chat 64</code> in the configured project. The standard GGUF server follows a separate path.</p>
<p>The new run reused 30 human OpenAssistant prompts in eight languages. Six counterbalanced blocks rotated engine order. Each launch had an eight-token warm-up and no cross-request prefix reuse. Memory counters cover the model process after each request. Peak unified memory and energy were not measured.</p>
<p>Our replay previously matched instrumented Uzu on 744 snapshots including recurrent state and BF16-rounded logits. The 10% decision rule requires a majority saving 10% and both lower confidence bounds above 10%. <b>${s.ten?'Passed':'Not met'} in the 128-token comparison.</b></p>
</footer></main></html>`
writeFileSync(file('Qwen-M4-v0.01.html'),html+'\n')
