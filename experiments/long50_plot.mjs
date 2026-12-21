// Draw paired time savings. All plots use validated rows from this run.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const root=process.argv[2]
const load=name=>JSON.parse(fs.readFileSync(root+'/'+name+'.json','utf8'))
const {comparisons:[revised,prior,installed]}=load('summary')
const ink='#142e44',muted='#52697a',good='#047664',bad='#ba492b',line='#d5dfe5',blue='#3659a6'
const pct=v=>(v>0?'+':'')+v.toFixed(Math.abs(v)<0.05?2:1)+'%'
const lang={en:'English',ko:'Korean',fr:'French',es:'Spanish',ar:'Arabic',de:'German',hi:'Hindi',ru:'Russian',zh:'Chinese',ja:'Japanese'}
let svg
function text(x,y,s,size=18,color=ink,bold=false,align='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+(bold?700:400)+'" text-anchor="'+align+'" fill="'+color+'">'+s+'</text>\n'
}
function rect(x,y,w,h,c){svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>\n'}
function start(height,top,title,description){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+height+'"><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  rect(0,0,1200,height,'#fff')
  text(40,42,'QWEN3.5-4B   /   APPLE M4   /   '+top,16,good,true)
  text(40,90,title,34,ink,true)
  text(40,129,description,18,muted)
}
function save(name){
  assert(!/NaN|undefined|Infinity/.test(svg))
  fs.writeFileSync(root+'/'+name+'.svg',svg+'</g></svg>\n')
}
function change(x,y,v){text(x,y,pct(v),20,v>=0?good:bad,true,'middle')}
const rule=y=>rect(40,y,1120,1,line)
function bar(x,y,v,scale){
  const w=v*scale,c=v>=0?good:bad
  rect(x+Math.min(0,w),y-14,Math.abs(w),16,c)
  text(x+w+(v>=0?7:-7),y,pct(v),16,c,true,v>=0?'start':'end')
}
start(910,'Q4_K_M   /   50 NEW PROMPTS','Does waiting longer to measure MTP help?',
 'Each row compares requests on identical input tokens. Positive values mean an improvement. Results are paired medians.')
const rows=[]
for(const [g,label] of [[revised,'Interleaved vs plain llama.cpp'],[installed,'Upfront vs plain llama.cpp'],[prior,'Interleaved vs upfront']]){
  for(const k of ['all',128,256,512])rows.push({label,k,r:k==='all'?g.all:g.budget[k]})
}
const scale=120/Math.max(5,...rows.map(({r})=>Math.abs(r.saved.median)))
for(const [j,{label,k,r}] of rows.entries()){
  const i=j%4,y=213+Math.floor(j/4)*213
  if(!i){
    text(40,y-35,label,21,ink,true)
    for(const [x,key] of [[516,'Time saved'],[790,'Faster replies'],[940,'Decode gain'],[1093,'Earlier text']])
      text(x,y-35,key,17,muted,true,'middle')
    rule(y-18)
    rect(516,y-14,1,132,'#92a6b2')
  }
  const at=y+i*36
  text(40,at,k==='all'?'All budgets':k+' output tokens',18,i?muted:ink,!i)
  bar(516,at,r.saved.median,scale)
  text(790,at,r.saved.wins+' / '+r.n,19,ink,true,'middle')
  change(940,at,r.decode.median)
  change(1093,at,r.first.median)
}
rule(792)
text(40,827,'Upfront uses the first three ordinary steps. Interleaved measures one ordinary step after verification passes 2, 4 and 6.',17,muted)
text(40,858,'Each pair ran once. The prompt types vary by budget. This cannot isolate the effect of output length alone.',17,muted)
text(40,888,'The baseline is the pinned unmodified llama.cpp fork with no draft model. Both MTP policies use three guesses.',17,muted)
save('long50')

start(805,'Q4_K_M   /   10 LANGUAGES','Where did the revised policy gain or lose time?',
 'Whole-request time saved against plain llama.cpp. Each cell represents a single prompt. Green means faster, orange slower.')
const types=['chat','guide','explain','plan','story']
const labels=['Advice','How-to','Explanation','Plan','Story']
for(const [j,type] of types.entries()){
  const x=194+j*195
  text(x+84,192,labels[j],19,ink,true,'middle')
  text(x+84,221,j===4?'256 or 512':j===3?'256 tokens':'128 tokens',16,muted,false,'middle')
  for(const [i,[id,name]] of Object.entries(lang).entries()){
    const y=242+i*43, p=revised.pairs.find(t=>t.task===id+'_'+type)
    if(!j)text(40,y+26,name,18,ink,true)
    const v=p.saved
    svg+='<g opacity="'+Math.min(.85,.04+Math.abs(v)/42)+'">'
    rect(x,y,168,39,v>=0?good:bad)
    svg+='</g>'
    text(x+84,y+26,pct(v)+(j===4&&p.cap===256?' *':''),18,Math.abs(v)>23?'#fff':ink,true,'middle')
  }
}
rule(691)
text(40,727,'* German and Hindi stories used 256 tokens. The other eight stories used 512. All inputs were synthetic.',17,muted)
text(40,763,'Use these as individual examples. One request per task in each language gives no reliable language ranking.',17,muted)
save('prompts')

if(fs.existsSync(root+'/bf16.json')){
  const bf=load('bf16')
  start(803,'BF16   /   10 CONVERSATIONS','Interleaved MTP compared with Modular MAX',
    '128 generated tokens per request. Both engines received the same input IDs. Green means the interleaved path was faster.')
  const s=171/Math.max(1,...bf.pairs.map(p=>Math.abs(p.saved)))
  for(const [x,label] of [[520,'Time saved'],[850,'Decode gain'],[999,'Earlier text'],[1117,'Match']])
    text(x,182,label,17,muted,true,'middle')
  rule(196)
  rect(520,206,1,365,'#92a6b2')
  bf.pairs.forEach((p,i)=>{
    const y=231+37*i
    text(40,y,lang[p.task.split('_')[0]],18,ink,true)
    bar(520,y,p.saved,s)
    change(850,y,p.decode)
    change(999,y,p.first)
    text(1117,y,p.exact?'Yes':'No',17,p.exact?good:muted,true,'middle')
  })
  rule(590)
  text(40,629,'Paired median',20,ink,true)
  change(520,629,bf.saved.median)
  change(850,629,bf.decode.median)
  change(999,629,bf.first.median)
  text(1117,629,bf.exact+'/10',17,ink,true,'middle')
  text(40,680,'Pooled decode rate',18,muted,true)
  const fmt=k=>bf[k].pooled.toFixed(2)+' tokens/s'
  text(282,680,'Our BF16 GGUF + Q4 draft     '+fmt('mtp3-spread-bf16'),18,good,true)
  text(777,680,'MAX BF16     '+fmt('max-bf16'),18,blue,true)
  rule(708)
  text(40,742,'MAX used the original BF16 safetensors and no draft model. Each engine ran alone with a warm server.',17,muted)
  text(40,773,'Match means identical output text. Different outputs can change workload. Answer quality was not scored.',17,muted)
  save('max')
}
