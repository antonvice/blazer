// Reconcile decoded tokens against the actual batch schedule, including shutdown.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out,phase]=process.argv.slice(2)
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
const json=f=>JSON.parse(read(f))
const lines=f=>read(f).split('\n').map(JSON.parse)
const save=(f,obj)=>fs.writeFileSync(out+'/'+f+'.json',JSON.stringify(obj,null,2)+'\n')
const hash=s=>createHash('sha256').update(s).digest('hex')
const sum=a=>a.reduce((x,y)=>x+y,0)
const med=a=>{
  assert(a.length && a.every(Number.isFinite))
  const s=a.toSorted((x,y)=>x-y)
  return (s[s.length>>1]+s[(s.length-1)>>1])/2
}
const map=(keys,f)=>Object.fromEntries(keys.map(k=>[k,f(k)]))
const plain='stock-fresh-q4',stock='mtp3-stock-q4',current='mtp3-kv-q4',smart='mtp3-smart-q4',keep='mtp3-keep-q4'
const bf='mtp3-smart-bf16',max='max-bf16'
const metrics=['ms','ttft_ms','decode_tps']
const traces=[]
function validate(rows,arms,inputs,cap){
  const keys=Object.keys(inputs)
  assert.equal(rows.length,arms.length*keys.length)
  for(const r of rows) {
    assert.equal(r.input,'ids')
    assert.equal(r.round,1)
    assert(r.ms>r.ttft_ms && r.ttft_ms>0 && r.prompt_length_match && r.text)
    assert.equal(r.prompt_tokens,inputs[r.task].tokens.length)
    assert.equal(r.output_tokens,cap)
    assert.equal(r.finish,'length')
    assert.equal(hash(r.text),r.sha256)
    assert(Math.abs(r.decode_tps-1000*(cap-1)/(r.ms-r.ttft_ms))<1e-7)
    if(r.arm===max){
      assert(r.prompt_ids_match)
      assert.equal(r.ids.length,cap)
    }else{
      assert.equal(r.timings.cache_n,0)
      if(r.arm!==plain)assert(r.timings.draft_n>0)
    }
  }
  for(const task of keys){
    const group=rows.filter(r=>r.task===task)
    assert.deepEqual(group.map(r=>r.arm).sort(),arms.toSorted())
    if(arms.length>1)group.forEach((r,i)=>r.order=i+1)
  }
}
function stages(rows,dir,arm){
  const log=read(dir+'/'+arm+'.log')
  const requests=rows.filter(r=>r.arm===arm)
  const blocks=log.split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(2)
  assert.equal(blocks.length,requests.length)
  const adaptive=arm!==current
  if(adaptive)assert(log.includes('LAB_SMART ready rows=65536 reserve=16384'))
  for(const [i,r] of requests.entries()){
    const block=blocks[i]
    // llama.cpp's logger can print a timestamp immediately before a marker.
    const arrays=k=>[...block.matchAll(new RegExp('\\bLAB_'+k+' (\\[[0-9,-]+\\])','g'))].map(m=>JSON.parse(m[1]))
    const steps=arrays('STAGE'),decode=steps.filter(s=>!s[0])
    assert.equal(sum(steps.filter(s=>s[0]).map(s=>s[1])),r.prompt_tokens)
    assert.equal(sum(decode.map(s=>s[1]-1)),r.timings.draft_n)
    assert.equal(sum(decode.map(s=>Math.max(0,s[2]))),r.timings.draft_n_accepted)
    assert.equal(decode.length+r.timings.draft_n_accepted,r.output_tokens-1)
    assert(decode.every(([,n,a,d,t,,e])=>n>=1 && n<=4 && (n===1?a===-1:a>=0&&a<n) && t>0 && e>=d+t))
    r.full=block.includes('drafting with the full head')
    r.draft_ms=sum(decode.map(s=>s[3]))/1000
    r.target_ms=sum(decode.map(s=>s[4]))/1000
    r.passes=decode.length
    const heads=arrays('HEAD'),refresh=arrays('REFRESH'),prices=arrays('PRICE')
    if(adaptive){
      assert.equal(heads.length,1)
      assert.equal(heads[0][0],1)
      assert.equal(heads[0][3],0)
      assert(refresh.length<=1 && refresh.every(h=>h[3]===0))
      assert(block.includes('LAB_FILL early'))
      r.selected=heads[0][1]
      r.refresh=refresh.length
      r.head_ms=sum([...heads,...refresh].map(h=>h[4]))/1000
      if(arm!==keep){
        const probes=arm==='mtp3-spread-q4'?[2,5,8]:[0,1,2]
        assert(probes.every(i=>decode[i][1]===1))
        const solo=med(probes.map(i=>decode[i][4]))
        r.initial_solo_ms=solo/1000
        let k=0
        r.stopped=false
        assert(prices.length)
        for(const [cost,elapsed,n,hits,halt] of prices){
          assert(!r.stopped && cost===solo && n===8)
          const window=[]
          while(window.length<n && k<decode.length){
            if(!probes.includes(k))window.push(decode[k])
            k++
          }
          assert(window.length===n && window.every(s=>s[1]===4))
          assert.equal(sum(window.map(s=>s[2])),hits)
          assert.equal(sum(window.map(s=>s[6])),elapsed)
          assert.equal(halt,Number(100*elapsed>108*cost*(n+hits)))
          if(halt){
            r.stopped=true
            r.solo_after=decode.length-k
            assert(decode.slice(k).every(s=>s[1]===1 && s[3]===0))
            if(r.solo_after>=3)r.later_solo_ms=med(decode.slice(k).map(s=>s[4]))/1000
          }
        }
        if(!r.stopped)assert(decode.slice(k).filter(s=>s[1]===4).length<=8)
      }else assert(!prices.length)
    }
    traces.push({task:r.task,arm,heads,refresh,prices,steps})
  }
}
function summary(rows){
  const drafts=sum(rows.map(r=>r.timings?.draft_n||0)),accepted=sum(rows.map(r=>r.timings?.draft_n_accepted||0))
  return {n:rows.length,...map(metrics,k=>med(rows.map(r=>r[k]))),
    pooled:1000*sum(rows.map(r=>r.output_tokens-1))/sum(rows.map(r=>r.ms-r.ttft_ms)),
    total:sum(rows.map(r=>r.ms)),drafts,accepted,
    ...(rows[0].passes?{full:rows.filter(r=>r.full).length,draft_ms:med(rows.map(r=>r.draft_ms)),
      target_ms:med(rows.map(r=>r.target_ms)),passes:sum(rows.map(r=>r.passes))}:{}),
    ...(rows[0].selected!=null?{selected:med(rows.map(r=>r.selected)),head_ms:med(rows.map(r=>r.head_ms)),
      refresh:sum(rows.map(r=>r.refresh)),shutdowns:rows.filter(r=>r.stopped).length,
      solo_after:sum(rows.map(r=>r.solo_after||0))}:{})}
}
function compare(rows,a,b){
  const pairs=rows.filter(r=>r.arm===a).map(r=>{
    const ref=rows.find(p=>p.arm===b&&p.task===r.task)
    assert(ref && ref.output_tokens===r.output_tokens && ref.prompt_tokens===r.prompt_tokens)
    return {task:r.task,match:r.sha256===ref.sha256,full:r.full,stopped:r.stopped,
      ...map(metrics,k=>100*(r[k]/ref[k]-1))}
  })
  function group(p){
    return !p.length?null:{n:p.length,matches:p.filter(x=>x.match).length,both:p.filter(x=>x.ttft_ms<0&&x.decode_tps>0).length,
      ...map(metrics,k=>({pct:med(p.map(x=>x[k])),wins:p.filter(x=>k==='decode_tps'?x[k]>0:x[k]<0).length}))}
  }
  const result={a,b,...group(pairs),pairs,exact:group(pairs.filter(x=>x.match))}
  if(pairs.length===32){
    for(const type of ['chat','report'])result[type]=group(pairs.filter(x=>x.task.endsWith('_'+type)))
    result.halves=[group(pairs.slice(0,16)),group(pairs.slice(16))]
    result.byLanguage=map([...new Set(pairs.map(x=>x.task.split('_')[0]))],lang=>group(pairs.filter(x=>x.task.startsWith(lang+'_'))))
    // Keep chat and report together when checking sensitivity to language mix.
    const langs=Object.keys(result.byLanguage)
    assert.equal(langs.length,16)
    const clusters=langs.map(lang=>pairs.filter(x=>x.task.startsWith(lang+'_')))
    assert(clusters.every(c=>c.length===2))
    let seed=20261216
    const samples=map(metrics,()=>[])
    for(let r=0;r<10000;r++){
      const draw=[]
      for(let j=0;j<16;j++){
        seed=(Math.imul(1664525,seed)+1013904223)>>>0
        draw.push(...clusters[seed>>>28])
      }
      for(const k of metrics)samples[k].push(med(draw.map(p=>p[k])))
    }
    result.languageBootstrap95=map(metrics,k=>{
      const values=samples[k].sort((a,b)=>a-b)
      return [values[249],values[9749]]
    })
  }
  console.log(a,b,result.matches,'matches',...metrics.map(k=>k+' '+result[k].pct.toFixed(2)+'% ('+result[k].wins+')'))
  return result
}
function q4(check){
  const dir=check?'check':'test'
  const inputs=json(dir+'/prompts.json'),rows=lines(dir+'/requests.jsonl')
  const arms=check?[current,smart,keep]:[plain,stock,current,smart]
  validate(rows,arms,inputs,check?64:80)
  for(const arm of arms)if(arm!==stock&&arm!==plain)stages(rows,dir,arm)
  if(!check){
    assert.deepEqual(inputs,json('render/prompts.json'))
    for(const t of ['chat','report']){
      const tasks=rows.filter(r=>r.task.endsWith('_'+t))
      for(const a of arms){
        const own=tasks.filter(r=>r.arm===a)
        for(let j=1;j<=4;j++)assert.equal(own.filter(r=>r.order===j).length,4)
        for(const b of arms)if(a!==b)assert.equal(own.filter(r=>r.order<tasks.find(x=>x.arm===b&&x.task===r.task).order).length,8)
      }
    }
  }
  const pairs=check?[[smart,current],[keep,current],[smart,keep]]:
    [[smart,plain],[smart,stock],[smart,current],[current,plain],[current,stock],[stock,plain]]
  return {rows,data:map(arms,a=>summary(rows.filter(r=>r.arm===a))),pairs:pairs.map(([a,b])=>compare(rows,a,b))}
}
if(phase==='followup'){
  const dir='followup',spread='mtp3-spread-q4',arms=[plain,smart,spread]
  const inputs=json(dir+'/prompts.json'),rows=lines(dir+'/requests.jsonl')
  const tasks=JSON.parse(fs.readFileSync('results/polyglot/followup-prompts.json'))
  assert.deepEqual(Object.keys(inputs),Object.keys(tasks))
  for(const key of Object.keys(tasks))assert(inputs[key].prompt.includes(tasks[key][0].content))
  validate(rows,arms,inputs,80)
  const orders=Object.keys(tasks).map(t=>rows.filter(r=>r.task===t).map(r=>r.arm).join('/'))
  assert.equal(new Set(orders).size,6)
  assert(orders.every(o=>orders.filter(x=>x===o).length===2))
  for(const arm of [smart,spread])stages(rows,dir,arm)
  const data=map(arms,a=>summary(rows.filter(r=>r.arm===a)))
  const pairs=[[spread,plain],[smart,plain],[spread,smart]].map(([a,b])=>compare(rows,a,b))
  save('followup',{data,pairs,inputs,rows,traces})
}else if(phase==='check'){
  const check=q4(true)
  save('check',{...check,traces})
}else if(phase==='test'||phase==='final'){
  const inputs=json('render/prompts.json')
  const tasks=Object.keys(inputs)
  const prompts=JSON.parse(fs.readFileSync('results/polyglot/prompts.json'))
  assert.equal(tasks.length,32)
  assert.deepEqual(tasks,Object.keys(prompts))
  for(const k of tasks)assert(inputs[k].prompt.includes(prompts[k][0].content))
  const q=q4(false)
  save('inputs',inputs)
  const sets={q4:{data:q.data,pairs:q.pairs}}
  if(phase==='final'){
    const rows=[]
    for(let i=0;i<2;i++){
      const d='bf'+i,batch=json(d+'/prompts.json')
      assert.deepEqual(batch,Object.fromEntries(Object.entries(inputs).slice(16*i,16*i+16)))
      for(const arm of [bf,max]){
        const group=lines(d+'/'+arm+'.jsonl')
        validate(group,[arm],batch,80)
        assert.deepEqual(group.map(r=>r.task),Object.keys(batch))
        if(arm===bf)stages(group,d,arm)
        rows.push(...group)
      }
    }
    sets.bf={data:map([bf,max],a=>summary(rows.filter(r=>r.arm===a))),pairs:[compare(rows,bf,max)]}
    q.rows.push(...rows)
  }
  save('summary',sets)
  save('stages',traces)
  fs.writeFileSync(out+'/requests.jsonl',q.rows.map(r=>JSON.stringify(r)).join('\n')+'\n')
}else throw Error('Expected check, test or final')
