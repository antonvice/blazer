import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,interval} from './step_stats.mjs'
const dir=(process.argv[2]||'research/uzu')+'/'
const read=name=>readFileSync(dir+name+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
const tasks=['guitar','sphere','circuit','facts','travel','ethics']
const names={uzu:'Uzu 0.7.5',mojo:'Mojo expanded',sdot:'ARM SDOT',packed:'Mojo lookup',hash:'Mojo arithmetic'}
const colors={uzu:'#13539a',mojo:'#008571',sdot:'#914b30',packed:'#7948a4',hash:'#ba690f'}
const mean=a=>a.reduce((s,r)=>s+r,0)/a.length
const med=(a,key)=>median(a.map(r=>r[key]))
const saved=(a,b)=>100*(1-a/b)
function summarize(key,arms){
  const data=read(key),byTask=[]
  assert.equal(data.length,arms.length*12)
  for(const task of tasks){
    const x=data.filter(r=>r.task===task)
    assert.equal(new Set(x.map(r=>r.input)).size,1)
    assert.equal(new Set(x.filter(r=>r.ids).map(r=>r.ids)).size,1)
    const result={task,input:x[0].input}
    const get=arm=>x.filter(r=>r.arm===arm)
    for(const arm of arms){
      const a=get(arm)
      assert.deepEqual(a.map(r=>r.round),[1,2])
      assert(a.every(r=>r.n===16&&r.ms>r.ttft&&r.ttft>0))
      result[arm]={ms:a.map(r=>r.ms),matches:a.filter((r,i)=>r.sha===get('uzu')[i].sha).length,
        saved:saved(med(a,'ms'),med(get('uzu'),'ms'))}
    }
    byTask.push(result)
  }
  const engine={}
  for(const arm of arms){
    const a=data.filter(r=>r.arm===arm)
    const base=r=>data.find(b=>b.arm==='uzu'&&b.round===r.round&&b.task===r.task)
    const same=a.filter(r=>r.sha===base(r).sha)
    const byChat=byTask.map(t=>t[arm])
    engine[arm]={ms:med(a,'ms'),ttft:med(a,'ttft'),rate:med(a,'rate'),wins:a.filter(r=>r.ms<base(r).ms).length,
      same:same.length,sameWins:same.filter(r=>r.ms<base(r).ms).length,
      sameSaved:median(same.map(r=>saved(r.ms,base(r).ms))),saved:med(byChat,'saved'),ci:interval(byChat),
      both:byChat.filter((t,j)=>t.ms.every((m,i)=>m<byTask[j].uzu.ms[i])).length}
  }
  const load=data.map(r=>r.load)
  return {load:[Math.min(...load),median(load),Math.max(...load)],engine,byTask}
}
const report={chats:summarize('chats',['uzu','mojo','sdot'])}
if(existsSync(dir+'repeat.jsonl')){
  report.repeat=summarize('repeat',['uzu','mojo','sdot','packed'])
  const data=read('repeat')
  report.lookupMatches=data.filter(r=>r.arm==='packed'&&data.some(
    b=>b.arm==='mojo'&&b.task===r.task&&b.round===r.round&&b.sha===r.sha)).length
}
if(existsSync(dir+'paired.jsonl')){
  const data=read('paired')
  assert.equal(data.length,18)
  report.paired={}
  for(const [arm,rows] of [['mojo',2],['packed',5],['hash',6]]){
    const a=data.filter(r=>r.rows===rows)
    assert.equal(new Set(a.map(r=>r.j+'-'+r.round)).size,6)
    for(const r of a)assert.deepEqual(r.tokens,data.find(b=>b.j===r.j).tokens)
    report.paired[arm]={ms:med(a,'ms'),ttft:med(a,'ttft_ms'),rate:med(a,'tps'),
      wins:a.filter(r=>r.ms<data.find(b=>b.rows===2&&b.round===r.round&&b.j===r.j).ms).length}
  }
}
writeFileSync(dir+'summary.json',JSON.stringify(report,null,2)+'\n')

// Both dots are measured requests. A bar ends at their average.
const left=190,width=720
let svg=''
function text(x,y,s,size=16,weight=400,color='#17324c'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+weight+'" fill="'+color+'">'+s+'</text>'
}
function rect(x,y,w,h,color){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="3" fill="'+color+'"/>'
}
function chart(key,{byTask,engine}){
  const arms=Object.keys(engine),gap=arms.length*20+31
  const max=5*Math.ceil(Math.max(...byTask.flatMap(t=>arms.flatMap(a=>t[a].ms)))/5000)
  const pixels=width/(1000*max),end=136+gap*6
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="'+(end+82)+'" font-family="Helvetica, Arial, sans-serif">'
  rect(0,0,1050,end+82,'#fbfcfe')
  text(30,41,'Qwen3.5-4B-S   /   Apple M4',29,700)
  text(30,72,'Time to return 16 tokens over local HTTP, in seconds. Shorter is faster.',18)
  arms.forEach((arm,i)=>{
    const x=31+i*223
    rect(x,93,16,13,colors[arm])
    text(x+24,106,names[arm],16,600)
  })
  for(let j=0;j<=max;j+=5){
    const x=left+j*1000*pixels
    rect(x,145,1,end-146,'#d7dfeb')
    text(x-5,137,j,14)
  }
  const labels=['Learn guitar','Dyson sphere','Circuit · IT','Facts · FR','Travel · ES','Ethics']
  byTask.forEach((t,j)=>{
    const y=157+j*gap
    text(30,y+20,labels[j],17,600)
    text(30,y+41,t.input+' input tokens',14,400,'#516879')
    arms.forEach((arm,i)=>{
      const x=t[arm],avg=mean(x.ms),v=y+20*i
      rect(left,v,avg*pixels,10,colors[arm])
      for(const ms of x.ms)svg+='<circle cx="'+(left+ms*pixels)+'" cy="'+(v+5)+'" r="4" fill="#fff" stroke="'+colors[arm]+'" stroke-width="2"/>'
      text(934,v+10,(avg/1000).toFixed(2)+(arm!=='uzu'&&x.matches===2?'  =':''),15,600,colors[arm])
    })
  })
  text(30,end+20,'Bars show means. Circles show both orders. An equals sign marks identical reply bytes to Uzu in both runs.',16)
  text(30,end+47,'Shared adapted checkpoint  /  warm engines  /  prefix caching off  /  '+(key==='chats'?'first block':'repeat with packed lookup'),15,400,'#516879')
  writeFileSync(dir+key+'.svg',svg+'</svg>\n')
}
chart('chats',report.chats)
if(report.repeat)chart('repeat',report.repeat)
if(report.paired){
  const data=read('paired'),check=JSON.parse(readFileSync(dir+'check-all.json'))
  assert(check.ok)
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="390" font-family="Helvetica, Arial, sans-serif">'
  rect(0,0,1050,390,'#fbfcfe')
  text(30,42,'Smaller weight reads cost more time here',28,700)
  text(30,75,'Qwen3.5-4B-S on M4   /   3 calibration prompts × 2 orders   /   all 10 output tokens match',17)
  text(30,123,'Mojo kernel',16,600)
  text(238,123,'Projection data',16,600)
  text(449,123,'Seconds per request',16,600)
  for(const [i,arm] of ['mojo','packed','hash'].entries()){
    const y=148+i*56,value=report.paired[arm],gb=(i?check.packed:check.expanded)/1e9
    text(30,y+16,names[arm].slice(5),18,600)
    rect(238,y,gb*28,21,colors[arm])
    text(364,y+16,gb.toFixed(2)+' GB',15)
    rect(449,y,value.ms/24,21,colors[arm])
    for(const r of data.filter(r=>r.rows===[2,5,6][i]))
      svg+='<circle cx="'+(449+r.ms/24)+'" cy="'+(y+10)+'" r="4" fill="#fff" stroke="'+colors[arm]+'" stroke-width="2"/>'
    text(930,y+16,(value.ms/1000).toFixed(2)+' s',17,600)
  }
  text(30,330,'Bars show medians. Dots show all six warm worker times per kernel. No HTTP or model loading.',16)
  text(30,359,'Projection data counts encoded weights once. Both direct paths retain expanded prompt weights in RAM.',15,400,'#516879')
  writeFileSync(dir+'paired.svg',svg+'</svg>\n')
}
