// Rebuild the figures from the checked-in measurements with Node and librsvg.
import {readFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const read=file=>readFileSync(file,'utf8')
const runs=JSON.parse(read('requests.json')), scores=JSON.parse(read('training.json'))
const ink='#142842',muted='#506780',teal='#007F78',blue='#3C62B2',gray='#91A3B6',accent='#AC531F'
const sec=n=>(n/1000).toFixed(1),gib=n=>(n/2**30).toFixed(2),pct=x=>(100*x).toFixed(1)+'%'
let svg
function label(x,y,t,w=500,s=19,c=ink,right=false){
  svg+='<text x="'+x+'" y="'+y+'" fill="'+c+'" font-size="'+s+'" font-weight="'+w+'" text-anchor="'+(right?'end':'start')+'">'+t+'</text>'
}
function rect(x,y,w,h,c,r=4){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'" rx="'+r+'"/>'
}
function header(title,sub){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1360" height="910" font-family="Helvetica Neue, Arial, sans-serif">'
  rect(0,0,1360,910,'#F3F6FA',0)
  label(54,52,'BLAZER    /    INFERENCE RESEARCH',700,16,teal)
  label(1306,52,'QWEN4 35B A3B     •     UD-Q4_K_XL     •     M4 AIR 32 GiB',700,16,teal,true)
  label(54,111,title,700,42)
  label(55,151,sub,400,21,muted)
  rect(40,184,1280,430,'white',18)
}
function save(name,foot){
  label(52,874,foot,400,17,muted)
  execFileSync('rsvg-convert',['-o',name+'.png'],{input:svg+'</svg>'})
}
header('Time to first token on a 4,107-token document',
  'Same document and 48 generated tokens. Each bar shows one warm request. Lower is better.')
function titles(y,names){
  for(const [x,t] of names)label(x,y,t,700,16,muted,x>410)
}
titles(224,[[66,'CONFIGURATION'],[405,'TIME TO FIRST TOKEN'],[947,'TOK/S'],[1108,'PEAK GiB'],[1283,'MOVED GiB']])
const cases=[['base','Previous Blazer · 32 tokens'],['wide512','512-token batch'],['neural','512 + learned residency'],['ahead','Learned + prefetch'],['counts','512 + frequency'],['small','Frequency · 4 GiB cache'],['banks','Frequency · split banks']]
cases.forEach(([key,t],i)=>{
  const r=runs[key], y=264+i*52
  label(66,y,t,600,20)
  rect(405,y-20,368*r.ttft/runs.base.ttft,25,['base','wide512'].includes(key)?gray:i<4?blue:teal)
  label(417+368*r.ttft/runs.base.ttft,y,sec(r.ttft)+' s',700)
  for(const [x,n] of [[947,r.tps.toFixed(2)],[1108,gib(r.peakFoot)],[1283,gib(r.stats.batch_bytes)]])label(x,y,n,500,20,ink,true)
})
label(54,653,'Longer inputs with automatic cache sizing',700,28)
titles(691,[[58,'INPUT TOKENS'],[394,'CACHE MiB'],[627,'FIRST TOKEN'],[845,'REQUEST'],[1070,'DECODE TOK/S'],[1290,'PEAK GiB']])
;['planned','eight','sixteen','split16'].forEach((key,i)=>{
  const r=runs[key],y=724+i*36
  label(58,y,r.input.toLocaleString('en-US')+(key==='split16'?' • split banks':''),700,21,teal)
  for(const [x,n] of [[394,r.cacheMiB],[627,sec(r.ttft)+' s'],[845,sec(r.ms)+' s'],[1070,r.tps.toFixed(2)],[1290,gib(r.peakFoot)]])label(x,y,n,500,21,ink,true)
})
save('results','8 GiB cache above unless labeled. Peak is process footprint. Moved counts multi-token expert payload. Kernel and batch changes can alter text.')
header('Better predictions still cost time',
  'Two small neural networks rank experts and prompt states. Only verified routes and exact prefix matches are used.')
label(69,232,'Next-batch expert precision',700,26)
label(69,264,'Top 8 guesses  •  five held-out chats  •  32-token batches',400,18,muted)
label(697,232,'Real document prefill',700,26)
label(697,264,'4,107 tokens  •  8 GiB cache  •  512-token batches',400,18,muted)
for(const [i,[title,model,key]] of [['Last batch','last','counts'],['Moving average','ema','neural'],['Neural network','network','ahead']].entries()){
  const y=337+i*78,v=scores.expert_test[model].precision8,t=runs[key].ttft
  label(69,y,title,500,20)
  rect(260,y-23,300*v,27,i===2?blue:gray)
  label(577,y,pct(v),700,21)
  label(697,y,['Frequency','Neural','Neural + prefetch'][i],500,20)
  rect(907,y-23,250*t/110000,27,i===0?teal:blue)
  label(1170,y,sec(t)+' s',700,21)
}
label(69,553,'Accuracy includes already resident experts.',500,19,muted)
label(69,580,'The live predictor has to choose missing ones.',500,19,muted)
label(697,553,pct(runs.ahead.pred.batch_used/runs.ahead.pred.batch_guesses)+' of speculative prompt bytes were used.',600,19,accent)
label(697,580,'All three requests followed identical expert routes.',500,19,muted)
label(54,664,'Live prompt caching on Granite 1B',700,28)
label(54,699,'20 scripted requests per policy  •  2,018 input tokens  •  8 generated tokens each  •  FIFO ran first',400,19,muted)
titles(744,[[58,'CACHE'],[435,'TOKENS REUSED'],[843,'SUM OF FIRST-TOKEN TIMES'],[1284,'IDENTICAL REPLIES']])
for(const [i,mb] of [8,16].entries()){
  const data=JSON.parse(read('prefix'+mb+'.json')), y=781+39*i
  const parts=['0','1'].map(m=>data.filter(x=>x.mode===m))
  const totals=k=>parts.map(group=>group.reduce((a,b)=>a+b[k],0))
  const matched=parts[0].filter((v,j)=>v.hash===parts[1][j].hash).length
  label(58,y,mb+' MiB',700,21,teal)
  label(435,y,totals('cached').join(' → '),600,21,ink,true)
  label(843,y,totals('ttft').map(v=>(v/1000).toFixed(2)+' s').join(' → '),600,21,ink,true)
  label(1284,y,matched+' / 20',600,21,matched<20?accent:ink,true)
}
save('prediction','Arrows show FIFO to neural. The prefix model learned from synthetic histories. The expert model learned from 20 Qwen4 chats.')
