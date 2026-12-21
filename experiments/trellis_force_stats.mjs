// Recompute the gates from raw measurements. Never select questions by speed.
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {median,interval,sum} from './step_stats.mjs'

const dir=process.argv[2]||'research/uzu-force'
const read=f=>readFileSync(dir+'/'+f,'utf8')
const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
const json=f=>JSON.parse(read(f+'.json'))
const save=(f,r)=>writeFileSync(dir+'/'+f+'.json',JSON.stringify(r,null,2)+'\n')
const med=(a,f)=>median(a.map(f))
const range=a=>[Math.min(...a),Math.max(...a)]
const reference=json('reference')
function replay(name,n){
  const frames=rows(name),groups=Object.entries(Object.groupBy(frames,r=>r.task))
  assert.equal(groups.length,n)
  for(const [task,steps] of groups){
    const ref=reference.find(r=>r.task===task)
    assert.equal(steps.length,ref.completion_tokens+1)
    for(const [i,r] of steps.entries()){
      assert.equal(r.step,i)
      assert.equal(r.pos,ref.prompt_tokens+i)
      assert.equal(r.input,i?steps[i-1].uzu:-1)
      assert.equal(r.uzu,steps[i+1]?.input??-1)
    }
  }
  const mismatches={}
  for(const k of ['conv','state','logits']){
    mismatches[k]=frames.filter(r=>r[k].bad>0).length
    if(name!=='before')for(const r of frames)assert.deepEqual(r[k],{first:-1,bad:0,max:0,rms:0})
  }
  const predictions=frames.filter(r=>r.uzu>=0)
  const wrong=predictions.filter(r=>r.predicted!==r.uzu).length
  const argmax=frames.filter(r=>r.predicted!==r.argmax).length
  if(name!=='before')assert.equal(wrong+argmax,0)
  return {name,frames:frames.length,predictions:predictions.length,mismatches,wrong,argmax}
}
function ablate(file,key,baseline,count){
  const a=rows(file),groups=Object.groupBy(a,key)
  const controls=groups[baseline]
  assert.equal(controls.length,count)
  return Object.entries(groups).map(([mode,g])=>{
    assert.equal(g.length,count)
    const pairs=g.map(r=>{
      const c=controls.find(b=>b.task===r.task&&b.round===r.round)
      assert.deepEqual(c.tokens,r.tokens)
      return 100*(1-r.ms/c.ms)
    })
    return {mode,n:g.length,ms:med(g,r=>r.ms),decode:med(g,r=>r.decode_ms),ttft:med(g,r=>r.ttft_ms),
      saved:median(pairs),wins:pairs.filter(x=>x>0).length}
  })
}
const sme=r=>r.sme?r.cpu_rows||18432:0
const spans=Object.entries(Object.groupBy(rows('spans'),r=>r.cpu_rows)).map(([mode,g])=>{
  assert.equal(g.length,32)
  const shared=r=>Math.max(0,Math.min(r.cpu_end,r.gpu_end)-Math.max(r.cpu_start,r.gpu_start))
  return {mode,layers:g.filter(r=>shared(r)>0).length,overlapMs:1000*sum(g,shared),
    cpuMs:1000*sum(g,r=>r.cpu_end-r.cpu_start),gpuMs:1000*sum(g,r=>r.gpu_end-r.gpu_start)}
})
const checks={replay:[replay('before',4),replay('after',6),replay('packed-force',7),replay('extended',1),replay('serial-force',2),replay('async-force',2)],
  packed:ablate('packed',r=>r.rows,2,6),overlap:ablate('overlap',sme,0,8),confirm:ablate('confirm',sme,0,8),spans}
save('checks',checks)
if(process.argv.includes('--checks'))process.exit()

const {list}=json('sources'),data=rows('chats')
const arms=['prior','lab','uzu']
const triples=[],differences=[]
for(const {index,order,cap,lang,spare} of list){
  if(!data.length&&spare)break
  const group=data.splice(0,3)
  assert.deepEqual(group.map(r=>r.arm),order)
  for(const r of group){
    assert(r.index===index&&r.cap===cap&&r.input===group[0].input&&r.input+cap<=1024)
    assert(r.n>0&&r.n<=cap&&r.ms>r.ttft&&r.ttft>0&&r.sha.length===64)
    assert(Math.abs(r.tps-1000*(r.n-1)/(r.ms-r.ttft))<1e-6)
    if(process.argv.includes('--local')){
      const text=readFileSync('.cache/uzu/force/'+index+'-'+r.arm+'.txt')
      assert.equal(createHash('sha256').update(text).digest('hex'),r.sha)
      r.trimmed=createHash('sha256').update(text.toString().trimEnd()).digest('hex')
    }
  }
  const a=Object.fromEntries(group.map(r=>[r.arm,r]))
  assert(a.lab.ids&&a.lab.ids===a.prior.ids)
  if(a.lab.trimmed&&a.lab.sha!==a.uzu.sha)
    differences.push({index,lab:a.lab.trimmed,uzu:a.uzu.trimmed,trailingOnly:a.lab.trimmed===a.uzu.trimmed})
  triples.push({...a,index,order,cap,lang,spare,long:group.every(r=>r.n>=128)})
}
assert.equal(data.length,0)
const primary=triples.filter(t=>!t.spare),long=triples.filter(t=>t.long)
assert.equal(primary.length,30)
assert.equal(long.length,30)
assert.deepEqual(Object.values(Object.groupBy(primary,t=>t.order.join())).map(g=>g.length),Array(6).fill(5))
const completed=read('server.log').split('\n').filter(l=>l.includes('] completed'))
assert(completed.length>=triples.length+1&&completed.every(l=>l.includes('(0 cached')))
function measure(g,key,k='ms'){
  const delta=g.filter(t=>t[key][k]>0&&t.lab[k]>0).map(t=>({saved:100*(k==='tps'?1:-1)*(t.lab[k]/t[key][k]-1)}))
  const wins=delta.filter(x=>x.saved>0).length,ci95=delta.length>1?interval(delta):null
  return {n:delta.length,wins,pairedPct:med(delta,r=>r.saved),ci95,pass:wins*2>delta.length&&ci95?.[0]>0}
}
function stats(g){
  const m={n:g.length}
  for(const a of arms)m[a]={tokens:sum(g,t=>t[a].n),ms:med(g,t=>t[a].ms),tps:med(g,t=>t[a].tps),ttft:med(g,t=>t[a].ttft)}
  for(const arm of ['prior','uzu']){
    const equal=g.filter(t=>t.lab.n===t[arm].n),same=g.filter(t=>t.lab.sha===t[arm].sha)
    const ms=measure(g,arm),lengthMatched=measure(equal,arm)
    m['vs_'+arm]={ms,ttft:measure(g,arm,'ttft'),tps:measure(g,arm,'tps'),equal:lengthMatched,
      identical:measure(same,arm),speedGate:ms.pass&&lengthMatched.pass}
  }
  return m
}
const statsBy=f=>Object.fromEntries(Object.entries(Object.groupBy(primary,f)).map(([k,g])=>[k,stats(g)]))
const results={primary:stats(primary),long:stats(long),caps:statsBy(t=>t.cap),halves:[stats(primary.slice(0,15)),stats(primary.slice(15))],labPosition:statsBy(t=>t.order.indexOf('lab')),
  input:range(primary.map(t=>t.lab.input)),load:range(triples.flatMap(t=>arms.map(a=>t[a].load))),
  language:Object.fromEntries(Object.entries(Object.groupBy(primary,t=>t.lang)).map(([k,g])=>[k,g.length])),
  otherLengths:triples.filter(t=>t.spare||arms.some(a=>t[a].n!==t.cap)).map(t=>[t.index,t.cap,...arms.map(a=>t[a].n)]),
  changedVsUzu:primary.filter(t=>t.lab.sha!==t.uzu.sha).map(t=>t.index)}
if(process.argv.includes('--local'))save('trimmed',differences)
save('stats',results)
console.log(JSON.stringify(results.primary))
