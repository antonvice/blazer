import assert from 'node:assert/strict'
import fs from 'node:fs'
const [base,out,phase]=process.argv.slice(2)
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
const save=(name,result)=>fs.writeFileSync(out+'/'+name+'.json',JSON.stringify(result,null,2)+'\n')
function med(xs){
  const v=xs.toSorted((x,y)=>x-y)
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
function group(prefix,variant,n){
  const dir=prefix+'-'+variant+'/'
  const inputs=JSON.parse(read(dir+'prompts.json'))
  const rows=read(dir+'mtp3-smart-q4.jsonl').split('\n').map(JSON.parse)
  assert.deepEqual(rows.map(r=>r.task),Object.keys(inputs))
  for(const r of rows){
    assert.equal(r.input,'ids')
    assert.equal(r.timings.cache_n,0)
    assert.equal(r.prompt_tokens,inputs[r.task].tokens.length)
    assert.equal(r.output_tokens,n)
    assert(r.ms>r.ttft_ms && r.ttft_ms>0)
    r.variant=variant
    r.block=prefix
  }
  return rows
}
if(phase==='split'){
  const [control,test]=['baseline','both'].map(v=>group('split',v,24)[0])
  assert.equal(control.sha256,test.sha256)
  assert(test.timings.draft_n>0 && test.timings.draft_n===control.timings.draft_n)
  assert.equal(test.timings.draft_n_accepted,control.timings.draft_n_accepted)
  const log=read('split-both/mtp3-smart-q4.log').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).at(-1)
  assert(!log.includes('LAB_PRICE') && !read('split-baseline/mtp3-smart-q4.log').includes('LAB_PRICE'))
  const rows=[...log.matchAll(/LAB_DIRECT (\[[0-9,]+\])/g)].map(m=>JSON.parse(m[1]))
  const prompt=[]
  let k=0
  while(k<test.prompt_tokens){
    const [n,start,bytes]=rows.shift()
    assert.deepEqual([n,start,bytes],[Math.min(128,test.prompt_tokens-k),k*10240,n*10240])
    prompt.push([n,start,bytes])
    k+=n
  }
  assert(prompt.length>2 && rows.some(([n])=>n===4))
  assert(rows.every(([,start])=>start===0))
  console.log('Split prompt and drafts matched',prompt)
  save('split',{control,test,prompt})
}else if(phase==='timing'){
  const variants=['baseline','direct','trim','both']
  const rows=[0,1].flatMap(i=>variants.flatMap(a=>group(i,a,6)))
  assert.equal(rows.length,48)
  for(const t of new Set(rows.map(r=>r.task))){
    const set=rows.filter(r=>r.task===t)
    assert.equal(set.length,8)
    assert.equal(new Set(set.map(r=>r.sha256)).size,1)
  }
  const effects=variants.slice(1).map(a=>{
    const pairs=rows.filter(r=>r.variant===a).map(r=>{
      const b=rows.find(x=>x.block===r.block && x.task===r.task && x.variant==='baseline')
      return {task:r.task,block:r.block,firstSaved:100*(1-r.ttft_ms/b.ttft_ms),totalSaved:100*(1-r.ms/b.ms)}
    })
    const first=pairs.map(p=>p.firstSaved)
    return {a,first:med(first),wins:first.filter(v=>v>0).length,whole:med(pairs.map(p=>p.totalSaved)),
      byBlock:[0,1].map(i=>med(pairs.filter(p=>p.block===i).map(p=>p.firstSaved))),pairs}
  })
  console.log(effects.map(({pairs,...r})=>r))
  save('handoff',{effects,rows})
}else if(phase==='confirm'){
  const rows=read('confirm/requests.jsonl').split('\n').map(JSON.parse)
  const inputs=JSON.parse(read('confirm/inputs.json'))
  assert.equal(rows.length,48)
  for(const arm of ['baseline','both']){
    const log=read('confirm/'+arm+'.log')
    assert.equal([...log.matchAll(/LAB_FILL early /g)].length,25) // includes warmup
  }
  const pairs=[]
  for(const task of Object.keys(inputs)){
    const group=rows.filter(r=>r.task===task)
    assert.equal(group.length,4)
    assert.equal(new Set(group.map(r=>r.text)).size,1)
    assert(group.every(r=>r.input==='ids' && r.prompt_tokens===inputs[task].tokens.length &&
      r.output_tokens===24 && r.timings.cache_n===0 && r.timings.draft_n>0 && r.ms>r.ttft_ms && r.ttft_ms>0))
    for(const round of [1,2]){
      const ordered=group.filter(r=>r.round===round)
      const a=ordered.find(r=>r.arm==='both'), b=ordered.find(r=>r.arm==='baseline')
      assert(a && b && ordered.length===2)
      pairs.push({task,round,testFirst:ordered[0]===a,first:100*(1-a.ttft_ms/b.ttft_ms),saved:100*(1-a.ms/b.ms)})
    }
    assert(pairs.at(-2).testFirst!==pairs.at(-1).testFirst)
  }
  function summary(items){
    return {n:items.length,first:med(items.map(r=>r.first)),wins:items.filter(r=>r.first>0).length,
            whole:med(items.map(r=>r.saved)),finishedSooner:items.filter(r=>r.saved>0).length}
  }
  const all=summary(pairs),byOrder=[true,false].map(t=>summary(pairs.filter(r=>r.testFirst===t)))
  console.log(all,byOrder)
  save('confirmation',{all,byOrder,pairs,rows})
}else throw Error('Expected split, timing or confirm')
