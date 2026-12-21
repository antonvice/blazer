// Render the validated measurements only. Positive values mean improvement.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const root=process.argv[2]
const {q4,bf}=JSON.parse(fs.readFileSync(root+'/summary.json'))
const rows=fs.readFileSync(root+'/requests.jsonl','utf8').trim().split('\n').map(JSON.parse)
assert.equal(rows.length,192)
const plain='stock-fresh-q4',stock='mtp3-stock-q4',current='mtp3-kv-q4',smart='mtp3-smart-q4',max='max-bf16',native='mtp3-smart-bf16'
const names={zh:'Chinese',ja:'Japanese',ko:'Korean',ar:'Arabic',hi:'Hindi',th:'Thai',ru:'Russian',el:'Greek',vi:'Vietnamese',tr:'Turkish',de:'German',fr:'French',es:'Spanish',pt:'Portuguese',it:'Italian',en:'English'}
const ink='#152c42',gray='#536b80',blue='#3757a1',green='#02705a',loss='#b04523',rule='#dae5eb'
const vs=(a,b)=>[...q4.pairs,...bf.pairs].find(r=>r.a===a&&r.b===b)
const pct=x=>(x>0?'+':'')+x.toFixed(1)+'%'
let svg
function text(x,y,s,size=17,c=ink,bold=false,align='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-weight="'+(bold?700:400)+'" font-size="'+size+'" fill="'+c+'" text-anchor="'+align+'">'+s+'</text>\n'
}
function box(x,y,w,h,c){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>\n'
}
function start(h,title,detail,subtitle='16 LANGUAGES'){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  box(0,0,1200,h,'white')
  text(38,39,'QWEN3.5-4B     /     APPLE M4     /     '+subtitle,15,green,true)
  text(38,83,title,32,ink,true)
  text(38,116,detail,17,gray)
}
function save(name){
  assert(!/NaN|undefined|Infinity/.test(svg))
  fs.writeFileSync(root+'/'+name+'.svg',svg+'</g></svg>\n')
}
function change(x,y,value,size=18){
  text(x,y,pct(value),size,value<0?loss:green,true)
}
const line=y=>box(38,y,1120,1,rule)
const totals=id=>rows.filter(r=>r.arm===id)
function med(v){
  const s=v.toSorted((a,b)=>a-b)
  return (s[(s.length-1)>>1]+s[s.length>>1])/2
}
start(928,'How fast were the multilingual replies?',
 '32 new requests per engine, 80 output tokens each. Warm servers with identical input IDs. Compare within each target precision.')
const blocks=[
 [q4,[[plain,'Stock llama.cpp',gray],[stock,'Stock + MTP','#825688'],[current,'Fixed MTP',blue],[smart,'Adaptive + shutdown',green]]],
 [bf,[[max,'Modular MAX',gray],[native,'Adaptive + shutdown',green]]]
]
;[['Chat first text ↓','chat'],['Report first text ↓','report'],['Pooled decode ↑','pooled'],['Full request ↓','ms']].forEach(([title,k],i)=>{
  const x=247+232*i
  text(x,164,title,18,ink,true)
  for(const [j,[group,engines]] of blocks.entries()){
    const metric=id=>group.data[id][k]??med(totals(id).filter(r=>r.task.endsWith('_'+k)).map(r=>r.ttft_ms))
    const peak=Math.max(...engines.map(([id])=>metric(id)))
    for(const [p,[id,label,color]] of engines.entries()){
      const v=metric(id), y=(j?476:232)+p*45
      if(!i)text(38,y,label,17,color,true)
      box(x,y-15,124*v/peak,17,color)
      text(x+206,y,k==='pooled'?v.toFixed(2)+' t/s':(v/1000).toFixed(2)+' s',16,ink,false,'end')
    }
  }
})
text(38,198,'Q4_K_M    ·    GGUF',15,gray,true)
line(399)
text(38,437,'BF16    ·    MAX safetensors and our GGUF conversion with a Q4 draft head',15,gray,true)
line(554)
text(38,595,'Adaptive + shutdown compared with each control',22,ink,true)
;['Earlier first text','Decode gain','Time saved','Faster replies','Text matches'].forEach((k,i)=>text(304+172*i,634,k,16,gray,true))
;[[smart,plain,'Stock llama.cpp'],[smart,stock,'Stock + MTP'],[smart,current,'Fixed MTP'],[native,max,'MAX · BF16']].forEach(([a,b,label],i)=>{
  const r=vs(a,b),y=675+43*i
  text(38,y,label,18,ink,true)
  change(304,y,-r.ttft_ms.pct)
  change(476,y,r.decode_tps.pct)
  change(648,y,-r.ms.pct)
  text(820,y,r.ms.wins+' / '+r.n,18,ink,true)
  text(992,y,r.matches+' / '+r.n,18,ink,true)
})
line(836)
text(38,872,'Times are medians. Pooled decode divides tokens after first text by total decode time. Bars scale within each group.',16,gray)
text(38,902,'Percentages are medians of paired changes. Each language has one chat and one report request. Generation stops at the cap.',16,gray)
save('engines')

start(1276,'Where did adaptive MTP save time?',
  'Whole-request time saved for each 80-token answer. Green means faster. Orange means slower. Every column uses the same scale.')
const columns=[[smart,plain,'vs plain llama.cpp'],[smart,stock,'vs stock + MTP'],[smart,current,'vs fixed MTP'],[native,max,'vs MAX · BF16']]
const scale=Math.max(...columns.flatMap(([a,b])=>vs(a,b).pairs.map(p=>Math.abs(p.ms))))
for(const [i,[a,b,label]] of columns.entries()){
  const x=340+225*i
  text(x,159,label,17,ink,true,'middle')
  for(const [t,type] of ['chat','report'].entries()){
    const y0=217+t*514
    if(!i){
      line(y0-42)
      text(38,y0-13,type==='chat'?'Conversation':'Document report',17,ink,true)
    }
    const group=vs(a,b)
    text(x,y0-13,group[type].ms.wins+' / 16 faster',15,gray,true,'middle')
    box(x,y0,1,449,'#9aafba')
    for(const [j,lang] of Object.keys(names).entries()){
      const y=y0+18+28*j
      if(!i)text(38,y,names[lang],16,ink,true)
      const v=-group.pairs.find(p=>p.task===lang+'_'+type).ms
      const w=58*v/scale,color=v>=0?green:loss
      box(x+Math.min(w,0),y-12,Math.abs(w),14,color)
      text(x+w+Math.sign(v||1)*5,y,pct(v),14,color,true,v>=0?'start':'end')
    }
  }
}
line(1196)
text(38,1230,'The three Q4 columns share one target GGUF. MAX uses BF16 with no draft model. All prompts are synthetic.',16,gray)
text(38,1257,'One request per cell. Individual timings include background load and the cost of the policy itself.',16,gray)
save('languages')

start(866,'What did the new policy change?',
  'Q4_K_M only. Each chart compares the previous fixed-depth engine with adaptive vocabulary, shutdown and first-text changes.')
const signals=[
 ['Full vocabulary fallbacks',(_,d)=>d.full,'requests',0],
 ['Accepted draft tokens',(_,d)=>100*d.accepted/d.drafts,'%',1],
 ['Time spent drafting',(_,d)=>d.draft_ms/1000,'s',2],
 ['Target decode time',(_,d)=>d.target_ms/1000,'s',2],
 ['First text · conversation',r=>med(r.filter(p=>p.task.endsWith('_chat')).map(p=>p.ttft_ms))/1000,'s',2],
 ['First text · report',r=>med(r.filter(p=>p.task.endsWith('_report')).map(p=>p.ttft_ms))/1000,'s',2]
]
for(const [i,[title,get,u,dp]] of signals.entries()){
  const x=38+573*(i%2),y=173+163*Math.floor(i/2)
  text(x,y,title,20,ink,true)
  const values=[current,smart].map(id=>get(totals(id),q4.data[id]))
  values.forEach((v,j)=>{
    const c=j?green:blue
    text(x,y+40+40*j,j?'Adaptive':'Fixed',16,c,true)
    box(x+90,y+26+40*j,260*v/Math.max(0.001,...values),16,c)
    text(x+500,y+40+40*j,v.toFixed(dp)+' '+u,17,ink,true,'end')
  })
}
line(630)
const d=q4.data[smart]
text(38,673,'Shutdown and vocabulary changes',22,ink,true)
text(38,716,d.shutdowns+' / 32 requests stopped drafting. '+d.solo_after+' subsequent tokens used ordinary decoding.',19,ink,true)
text(38,758,'Median vocabulary update cost was '+d.head_ms.toFixed(1)+' ms. '+d.refresh+' requests refreshed the shortlist after their first four tokens.',17)
line(790)
text(38,823,'Times are medians per request. Acceptance is pooled. The two policies propose different numbers of tokens.',16,gray)
text(38,849,'Lower draft time can coincide with more target passes. Whole-request timing includes both effects.',16,gray)
save('policy')

// The follow-up has a different prompt mix. Keep it out of the main results.
const f=JSON.parse(fs.readFileSync(root+'/followup.json'))
const spread='mtp3-spread-q4', trials=[smart,spread].map(a=>f.pairs.find(r=>r.a===a&&r.b===plain))
assert(trials.every(r=>r.n===12 && r.matches===12))
start(828,'When should we measure ordinary decoding?',
 '12 additional conversations in 12 languages. Time saved against plain llama.cpp for the same 80 tokens. Green means faster.',
 'Q4_K_M FOLLOW-UP')
const limit=10*Math.ceil(Math.max(...trials.flatMap(r=>r.pairs.map(p=>Math.abs(p.ms))))/10)
for(const [i,group] of trials.entries()){
  const x=420+499*i
  text(x,167,i?'Measure after passes 2, 4 and 6':'Measure at the start',21,ink,true,'middle')
  text(x,199,group.ms.wins+' / 12 faster     ·     '+pct(-group.ms.pct)+' median time saved',17,gray,true,'middle')
  box(x,223,1,405,'#9aafba')
  for(const [j,{task}] of trials[0].pairs.entries()){
    const y=244+j*34, v=-group.pairs.find(p=>p.task===task).ms
    const w=190*v/limit, c=v>=0?green:loss
    if(!i)text(38,y,names[task.split('_')[0]],17,ink,true)
    box(x+Math.min(w,0),y-14,Math.abs(w),16,c)
    text(x+w+Math.sign(v||1)*6,y,pct(v),16,c,true,v>=0?'start':'end')
  }
  const d=f.data[group.a]
  const ref=med(f.rows.filter(r=>r.arm===group.a).map(r=>r.initial_solo_ms))
  text(x,675,ref.toFixed(1)+' ms per reference token     ·     '+d.shutdowns+' shutdowns',17,ink,true,'middle')
}
line(708)
text(38,749,'All three paths produced identical text. One observation per prompt and configuration. All six orders ran twice.',17,gray)
text(38,784,'The CLI measures at the start. The second schedule remains experimental. Neither schedule consistently won on first text.',16,gray)
save('followup')
