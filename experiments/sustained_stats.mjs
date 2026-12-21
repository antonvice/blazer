// Validate streamed replies, replay MTP decisions and compare only requests
// with the same task, budget and experiment. Positive time changes are slower.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out,...blocks]=process.argv.slice(2)
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
const lines=f=>read(f).split('\n').map(JSON.parse)
const save=(f,x)=>fs.writeFileSync(out+'/'+f+'.json',JSON.stringify(x,null,2)+'\n')
const map=(keys,fn)=>Object.fromEntries(keys.map(k=>[k,fn(k)]))
const sum=a=>a.reduce((s,x)=>s+x,0)
const median=a=>{
  assert(a.length && a.every(Number.isFinite))
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
const stock='stock-fresh-q4',fixed='mtp3-kv-q4',cost='mtp3-cost-q4',fused='mtp3-fused-q4'
const metrics=['ttft_ms','decode_tps','ms']
function summarize(rows){
  const arms=[...new Set(rows.map(r=>r.arm))]
  const data=map(arms,a=>{
    const group=rows.filter(r=>r.arm===a)
    const drafts=sum(group.map(r=>r.timings.draft_n??0))
    const accepted=sum(group.map(r=>r.timings.draft_n_accepted??0))
    const decoded=sum(group.map(r=>r.output_tokens-1))
    return {n:group.length,drafts,accepted,targetPasses:decoded-accepted,
      totalMs:sum(group.map(r=>r.ms)),pooledTps:1000*decoded/sum(group.map(r=>r.ms-r.ttft_ms)),
      ...map(metrics,k=>median(group.map(r=>r[k])))}
  })
  const compare=(a,b)=>{
    const pairs=rows.filter(r=>r.arm===a).map(r=>{
      const ref=rows.find(s=>s.block===r.block && s.task===r.task && s.round===r.round && s.arm===b)
      assert(ref && ref.budget===r.budget && ref.output_tokens===r.output_tokens)
      return {block:r.block,task:r.task,budget:r.budget,match:ref.sha256===r.sha256,
        ...map(metrics,k=>100*(r[k]/ref[k]-1))}
    })
    return {n:pairs.length,matches:pairs.filter(p=>p.match).length,
      ...map(metrics,k=>({pct:median(pairs.map(p=>p[k])),wins:pairs.filter(p=>k==='decode_tps'?p[k]>0:p[k]<0).length})),
      joint:pairs.filter(p=>p.ttft_ms<0 && p.decode_tps>0).length,pairs}
  }
  if(arms.includes(fused))return {data,shared:compare(fused,fixed)}
  const result={data,fixed:compare(fixed,stock)}
  if(arms.includes(cost))Object.assign(result,{cost:compare(cost,stock),direct:compare(cost,fixed)})
  return result
}

// Timings are observed on the client. Count actual tokens per interval
// because one event may carry more than one token near a boundary.
function windows(r){
  assert.equal(r.checkpoints.length,r.budget/128)
  let prev=1,first=r.ttft_ms
  return r.checkpoints.map(([n,ms],i)=>{
    assert(n>prev && n>=(i+1)*128 && n<=Math.min(r.budget,(i+1)*128+4))
    assert(ms>first && ms<=r.ms)
    const rate=(n-prev)*1000/(ms-first)
    prev=n
    first=ms
    return rate
  })
}

// Independent replay using the logged raw times. The GPU verifier sees a
// prefix only through the first rejection. Never count unseen suffixes as misses.
const smooth=(prev,x)=>prev?prev+.25*(Math.min(2*prev,Math.max(.5*prev,x))-prev):x
function replay(r,steps,pilot){
  let state,left=r.output_tokens-1,total=0,kept=0
  assert(steps.length)
  for(const x of steps){
    const [pass,full,limit,w,a,dus,vus]=x
    assert(x.length===12 && (full===0 || full===1) && dus>0 && vus>0)
    if(!state||state.full!==full){
      if(state)assert.equal(full,1)
      state={pass:0,full,d:0,v:[0,0,0],pool:0,hits:[0,0,0],tries:[0,0,0]}
    }
    const s=state
    assert.equal(pass,s.pass++)
    assert.equal(limit,Math.min(left-1,3))
    assert(w>=1 && w<=limit && a>=0 && a<=w)
    const forced=pass<3||(!pilot && pass%12===0)
    if(forced)assert.equal(w,Math.min(limit,pilot?3-pass:3))
    let prob=1,expected=1
    for(let j=0;j<w;j++){
      const conf=x[7+j]
      assert(conf>=0 && conf<=1)
      prob*=conf
      expected+=prob
      if(forced || j+1===limit)continue
      const now=pilot?s.v[j]:s.pool, next=pilot?s.v[j+1]:s.pool
      const gain=prob*(s.hits[j+1]+2)/(s.tries[j+1]+3)*(now+(j+1)*s.d)/expected
      const margin=gain-s.d-Math.min(s.d,Math.max(0,next-now))
      assert(Math.abs(x[10+j]-margin)<1,'decision margin mismatch')
      assert.equal(x[10+j]<=0,w===j+1)
    }
    for(let i=0;i<w && i<=a;i++){
      s.tries[i]++
      s.hits[i]+=Number(a>i)
    }
    s.d=smooth(s.d,dus/w)
    s.v[w-1]=smooth(s.v[w-1],vus)
    s.pool=smooth(s.pool,vus)
    left-=1+a
    total+=w
    kept+=a
  }
  assert(left===0||left===1)
  assert.equal(total,r.timings.draft_n)
  assert.equal(kept,r.timings.draft_n_accepted)
}
function trace(block,rows){
  const runs=read(block+'/'+cost+'.log').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(2)
  assert.equal(rows.length,runs.length)
  const requests=rows.map((r,i)=>{
    const steps=[...runs[i].matchAll(/^LAB_COST (\[.*?\])$/gm)].map(m=>JSON.parse(m[1]))
    replay(r,steps,block==='long')
    return {task:r.task,budget:r.budget,steps}
  })
  const steps=requests.flatMap(r=>r.steps)
  function counts(group){
    return {n:group.length,depths:map([1,2,3],k=>group.filter(x=>x[3]===k).length),
      proposals:sum(group.map(x=>x[3])),accepted:sum(group.map(x=>x[4])),
      draft_us:group.length?median(group.map(x=>x[5]/x[3])):null,
      verify_us:group.length?median(group.map(x=>x[6])):null}
  }
  const bins=[0,.4,.7,.9,1.01]
  const confidence=bins.slice(0,-1).map((lo,i)=>{
    const group=steps.filter(x=>x[7]>=lo && x[7]<bins[i+1])
    return {lo,n:group.length,mean:sum(group.map(x=>x[7]))/group.length,
      accepted:group.filter(x=>x[4]>0).length}
  })
  return {requests,confidence,all:counts(steps),compact:counts(steps.filter(x=>!x[1])),
    full:counts(steps.filter(x=>x[1])),
    byTask:map([...new Set(rows.map(r=>r.task))],t=>{
      const group=requests.filter(r=>r.task===t).flatMap(r=>r.steps)
      return {...counts(group),full:group.filter(x=>x[1]).length}
    })}
}

const summary={},raw=[],policy={},inputs={}
for(const block of blocks){
  const shared=block==='shared'
  const arms=shared?[fixed,fused]:[stock,fixed,cost]
  const rows=lines(block+'/requests.jsonl').map(r=>({block,...r,budget:r.budget??6}))
  inputs[block]=JSON.parse(read(block+'/prompts.json'))
  const tasks=Object.keys(inputs[block])
  const count=shared?4:3
  assert.equal(tasks.length,count)
  assert.equal(rows.length,arms.length*count*count)
  const budgets=shared?[6]:[128,256,512]
  for(const r of rows){
    assert(r.prompt_length_match && r.prompt_tokens===inputs[block][r.task].tokens.length)
    assert(r.timings.cache_n===0 && r.ms>r.ttft_ms && r.ttft_ms>0)
    assert(budgets.includes(r.budget) && r.finish==='length' && r.output_tokens===r.budget)
    assert(Math.abs((r.output_tokens-1)*1000/(r.ms-r.ttft_ms)-r.decode_tps)<1e-7)
    assert.equal(createHash('sha256').update(r.text).digest('hex'),r.sha256)
    if(block==='revised')r.interval_tps=windows(r)
  }
  for(const task of tasks)for(let round=1;round<=count;round++){
    const group=rows.filter(r=>r.task===task&&r.round===round)
    assert.deepEqual(group.map(r=>r.arm).sort(),arms.toSorted())
    for(const [j,r] of group.entries())r.position=j+1
  }
  if(shared){
    for(const t of tasks)
      assert.equal(rows.filter(r=>r.task===t&&r.arm===fixed&&r.position===1).length,count/2)
    const kernel=JSON.parse(fs.readFileSync(out+'/kernel.json'))
    const log=read(block+'/'+fused+'.log')
    const runs=log.split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(2)
    const tests=rows.filter(r=>r.arm===fused)
    assert.equal(runs.length,tests.length)
    for(const [i,chunk] of runs.entries()){
      const hits=[...chunk.matchAll(/^LAB_FUSED (\w+) (\d+) (\S+)/gm)]
      assert.equal(hits.length,64)
      assert.equal(new Set(hits.map(m=>m[3])).size,64)
      assert(hits.every(m=>m[1]===kernel.tile && +m[2]===tests[i].prompt_tokens))
    }
    assert(!read(block+'/'+fixed+'.log').includes('LAB_FUSED'))
  }else{
    for(const a of arms)for(const key of ['task','budget'])for(const k of key==='task'?tasks:budgets){
      const group=rows.filter(r=>r.arm===a && r[key]===k)
      assert.deepEqual(group.map(r=>r.position).sort(),[1,2,3])
      assert.equal(new Set(group.map(r=>key==='task'?r.budget:r.task)).size,3)
    }
    if(inputs.long)assert.deepEqual(inputs[block],inputs.long)
    if(block==='revised' && inputs.long)for(const r of rows){
      const ref=raw.find(s=>s.block==='long'&&s.task===r.task&&s.round===r.round&&s.arm===r.arm)
      assert.equal(r.budget,ref.budget)
      assert.equal(r.position,4-ref.position)
    }
    policy[block]=trace(block,rows.filter(r=>r.arm===cost))
  }
  const s=summary[block]={all:summarize(rows),byTask:map(tasks,t=>summarize(rows.filter(r=>r.task===t))),
    byLength:map(budgets,n=>summarize(rows.filter(r=>r.budget===n)))}
  if(block==='revised'){
    s.intervals=map(tasks,t=>map(arms,a=>rows.find(r=>r.arm===a&&r.task===t&&r.budget===512).interval_tps))
  }
  for(const [k,d] of Object.entries(s.all))if(k!=='data')
    console.log(block,k,d.matches+'/'+d.n,...metrics.map(t=>d[t].pct.toFixed(2)+'% ('+d[t].wins+')'))
  raw.push(...rows)
}
if(summary.long && summary.revised){
  // Only these two engines have the same policy in both blocks.
  const repeat=raw.filter(r=>['long','revised'].includes(r.block) && r.arm!==cost)
  summary.repeated={all:summarize(repeat),
    byLength:map([128,256,512],n=>summarize(repeat.filter(r=>r.budget===n))),
    byTask:map(Object.keys(inputs.long),t=>summarize(repeat.filter(r=>r.task===t)))}
}
save('summary',summary)
save('inputs',inputs)
save('policy',policy)
fs.writeFileSync(out+'/requests.jsonl',raw.map(r=>JSON.stringify(r)).join('\n')+'\n')
