// Validate prompt, proposal, replay and response accounting before comparing wall times.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out,...blocks]=process.argv.slice(2)
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
const lines=f=>read(f).split('\n').map(JSON.parse)
const save=(name,data)=>fs.writeFileSync(out+'/'+name+'.json',JSON.stringify(data,null,2)+'\n')
fs.mkdirSync(out,{recursive:true})
const sum=a=>a.reduce((x,y)=>x+y,0)
const median=a=>{
  assert(a.length && a.every(Number.isFinite))
  const v=a.toSorted((x,y)=>x-y)
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
const stock='stock-fresh-q4'
const depths=['mtp1-kv-q4','mtp2-kv-q4','mtp3-kv-q4']
const promptModes=[depths[2],'mtp3-delta-q4','mtp3-expand-q4']
const raw=[],traces={},inputs={},summary={},dispatch={}
function check(r,cap,prompt){
  assert.equal(r.prompt_tokens,prompt.tokens.length)
  assert(r.prompt_length_match && r.output_tokens===cap && r.finish==='length')
  assert.equal(createHash('sha256').update(r.text).digest('hex'),r.sha256)
  assert(r.text.length>0 && r.ttft_ms>0 && r.ms>r.ttft_ms)
  assert(Math.abs(1000*(cap-1)/(r.ms-r.ttft_ms)-r.decode_tps)<1e-7)
  if(r.arm==='max-bf16')assert(r.prompt_ids_match && r.ids.length===cap)
  else assert.equal(r.timings.cache_n,0)
}
function recordStages(block,arm,rows){
  const log=read(block+'/'+arm+'.log')
  const depth=Number(arm[3])
  assert(log.includes('LAB_SHORTLIST source=MTL0_Mapped enabled=1 max=65536'))
  const groups=[]
  for(const step of lines(block+'/'+arm+'.stages')){
    const [prompt,n,a,d,t,trim,total]=step
    if(prompt)groups.push([])
    assert(total>=d+t+trim && n>0)
    if(!prompt)assert(n<=depth+1 && (n===1?a===-1:a>=0 && a<n))
    groups.at(-1).push(step)
  }
  assert.equal(groups.length,rows.length+1)
  traces[block][arm]=groups
  if(arm===promptModes[1] || arm===promptModes[2]){
    const d=dispatch[block][arm]={}
    assert(!log.includes('LAB_AIR unavailable'))
    const lens=groups.map(g=>g[0][1])
    const expected=count=>lens.flatMap(n=>Array(count).fill(n))
    if(arm===promptModes[1]){
      const delta=[...log.matchAll(/LAB_DELTA 2 (\d+) 4 1/g)]
      const act=[...log.matchAll(/LAB_ACT 4 (\d+) ffn_swiglu-(\d+)/g)]
      assert.deepEqual(delta.map(x=>+x[1]),expected(24))
      assert.deepEqual(act.map(x=>+x[1]),expected(32))
      for(let start=0;start<act.length;start+=32)assert.equal(new Set(act.slice(start,start+32).map(x=>x[2])).size,32)
      d.delta=delta.length
      d.activations=act.length
    }else{
      const prepared=[...log.matchAll(/LAB_PREPARE (\S+) (\d+)/g)]
      assert.equal(prepared.length,64)
      const matrices=prepared.map(m=>m[1]).sort()
      assert.equal(new Set(matrices).size,64)
      d.bytes=sum(prepared.map(m=>+m[2]))
      assert.equal(d.bytes,64*9216*2560*2)
      const used=[...log.matchAll(/LAB_EXPAND (\d+) (\S+)/g)]
      assert.deepEqual(used.map(x=>+x[1]),expected(64))
      for(let start=0;start<used.length;start+=64)assert.deepEqual(used.slice(start,start+64).map(m=>m[2]).sort(),matrices)
      d.projections=used.length
    }
  }
  const output=g=>1+sum(g.slice(1).map(x=>1+Math.max(0,x[2])))
  assert.equal(output(groups[0]),8)
  for(const [i,r] of rows.entries()){
    const g=groups[i+1],steps=g.slice(1)
    assert.equal(g[0][1],r.prompt_tokens)
    assert.equal(output(g),r.output_tokens)
    r.target_prompt_ms=g[0][4]/1000
    r.passes=steps.length
    r.pattern=steps.map(x=>[x[1]-1,Math.max(0,x[2])])
    assert.equal(sum(r.pattern.map(x=>x[0])),r.timings.draft_n)
    assert.equal(sum(r.pattern.map(x=>x[1])),r.timings.draft_n_accepted)
    r.draft_ms=sum(steps.map(x=>x[3]))/1000
    r.target_ms=sum(steps.map(x=>x[4]))/1000
    r.pass_ms=median(steps.filter(x=>x[1]===depth+1).map(x=>x[4]/1000))
  }
}
function summarize(rows){
  const d={}
  for(const k of ['ttft_ms','ms','decode_tps','passes','target_prompt_ms','draft_ms','target_ms','pass_ms'])
    if(k in rows[0])d[k]=median(rows.map(r=>r[k]))
  if(rows[0].arm.startsWith('mtp')){
    assert(rows.every(r=>r.timings.draft_n>0 && r.timings.draft_n_accepted<=r.timings.draft_n))
    d.proposed=sum(rows.map(r=>r.timings.draft_n))
    d.accepted=sum(rows.map(r=>r.timings.draft_n_accepted))
  }
  if(rows[0].pattern){
    const proposals=rows.flatMap(r=>r.pattern)
    d.total_passes=proposals.length
    assert.equal(d.total_passes+d.accepted,sum(rows.map(r=>r.output_tokens-1)))
    d.byPosition=Array.from({length:+rows[0].arm[3]},(_,i)=>({
      offered:proposals.filter(x=>x[0]>i).length,accepted:proposals.filter(x=>x[1]>i).length}))
    assert(d.byPosition.at(-1).offered>0)
  }
  return d
}
function compare(candidate,control){
  const key=r=>[r.block,r.round,r.task]
  assert.deepEqual(candidate.map(key),control.map(key))
  const tasks=[...new Set(candidate.map(r=>r.task))]
  const p={matches:candidate.filter((r,i)=>r.text===control[i].text).length,n:candidate.length}
  if(candidate[0].pattern && control[0].pattern)
    p.sameDecisions=candidate.filter((r,i)=>JSON.stringify(r.pattern)===JSON.stringify(control[i].pattern)).length
  for(const k of ['ttft_ms','decode_tps','ms']){
    const changes=candidate.map((r,i)=>100*(r[k]/control[i][k]-1))
    const wins=v=>k==='decode_tps'?v>0:v<0
    const byTask=Object.fromEntries(tasks.map(t=>[t,median(changes.filter((_,i)=>candidate[i].task===t))]))
    const omit=tasks.map(t=>median(changes.filter((_,i)=>candidate[i].task!==t)))
    p[k]={pct:median(changes),wins:changes.filter(wins).length,byTask,omit:[Math.min(...omit),Math.max(...omit)],changes}
  }
  p.both=candidate.filter((r,i)=>r.ttft_ms<control[i].ttft_ms && r.decode_tps>control[i].decode_tps).length
  p.pass=p.matches===p.n && p.both>=Math.ceil(p.n*10/12) &&
    Object.values(p.ttft_ms.byTask).every(x=>x<0) && Object.values(p.decode_tps.byTask).every(x=>x>0)
  return p
}
function describe(data,refs){
  const a=Object.groupBy(data,r=>r.arm), arms={}, pairs={}
  for(const [arm,rows] of Object.entries(a)){
    arms[arm]=summarize(rows)
    for(const ref of refs)if(a[ref] && arm!==ref)pairs[arm+'_vs_'+ref]=compare(rows,a[ref])
  }
  return {arms,pairs}
}
for(const block of blocks){
  const data=lines(block+'/requests.jsonl')
  const prompts=inputs[block]=JSON.parse(read(block+'/prompts.json'))
  const a=Object.groupBy(data,r=>r.arm),names=Object.keys(a)
  const kernel=['prompt','second'].includes(block),live=block==='live'
  const coverage=block==='coverage'
  const count=live||coverage?2:4
  const cap=['chat','prompt'].includes(block)?24:32
  assert.equal(data.length,count*count*4)
  const restricted='mtp3-restricted-q4'
  const expected=coverage?[depths[2],restricted]:[stock,...(live?[depths[2]]:kernel?promptModes:depths)]
  assert.deepEqual(names.toSorted(),expected.sort())
  if(kernel){
    assert.deepEqual(prompts,inputs[block==='prompt'?'chat':'held'])
    const warm=JSON.parse(read(block+'/warm.json'))
    assert.deepEqual(warm.map(r=>r.arm),[stock,...promptModes])
    for(const r of warm)check(r,8,prompts[r.task])
    dispatch[block]={warm}
  }
  for(const r of data){
    check(r,cap,prompts[r.task])
    r.block=block
  }
  for(const task of Object.keys(prompts)){
    const group=data.filter(r=>r.task===task)
    assert.equal(group.length,count*count)
    for(let i=0;i<count;i++){
      assert.deepEqual(group.filter((_,j)=>j%count===i).map(r=>r.arm).sort(),names.toSorted())
      assert.deepEqual(group.filter(r=>r.round===i+1).map(r=>r.arm).sort(),names.toSorted())
    }
  }
  traces[block]={}
  if(live||coverage){
    const log=read(block+'/'+depths[2]+'.log')
    assert(!log.includes('LAB_STAGE') && log.includes('LAB_CATCHUP rows=4') && log.includes('LAB_SHORTLIST source=MTL0_Mapped enabled=1 max=65536'))
    assert(a[depths[2]].every(r=>r.timings.draft_n>0))
    dispatch[block]={events:[...log.matchAll(/\d+ of \d+ (?:generated|prompt) tokens outside the draft head subset, drafting with the full head/g)].map(m=>m[0])}
    if(coverage){
      assert.deepEqual(inputs.live,prompts)
      const alt=read(block+'/'+restricted+'.log')
      assert(alt.includes('LAB_CATCHUP rows=4') && alt.includes('LAB_SHORTLIST source=MTL0_Mapped enabled=1 max=65536'))
      assert(!alt.includes('drafting with the full head') && dispatch[block].events.length>0)
      for(const r of data){
        const ref=raw.find(t=>t.block==='live' && t.task===r.task && t.round===r.round && t.arm===stock)
        assert.equal(r.text,ref.text)
      }
    }
  }else for(const arm of names)if(arm.startsWith('mtp'))recordStages(block,arm,a[arm])
  raw.push(...data)
  summary[block]=describe(data,[stock,kernel||coverage?depths[2]:depths[0]])
}
if(summary.held && summary.chat)summary.combined=describe(raw.filter(r=>['chat','held'].includes(r.block)),[stock,...depths])
if(summary.prompt && summary.second)summary.kernels=describe(raw.filter(r=>['prompt','second'].includes(r.block)),[stock,depths[2]])
if(summary.combined && summary.kernels){
  // Same control and same depth-three build in both experiments. Keep the
  // untimed-internals public CLI comparison on different prompts separate.
  const common=raw.filter(r=>['chat','held','prompt','second'].includes(r.block) && [stock,depths[2]].includes(r.arm))
  assert.equal(common.length,128)
  summary.repeat=describe(common,[stock])
}
for(const [name,s] of Object.entries(summary))for(const [key,p] of Object.entries(s.pairs))
  if(key.endsWith(stock))console.log(name,key,p.matches,[p.ttft_ms,p.decode_tps,p.ms].map(x=>x.pct.toFixed(2)+'% ('+x.wins+')').join(' '),'both',p.both)
save('stages',traces)
save('inputs',inputs)
save('summary',summary)
save('dispatch',dispatch)
if(summary.live){
  const cli=JSON.parse(read('cli/cli.json'))
  assert.equal(cli.requests.length,18)
  for(const depth of ['compact','two','three']){
    for(const task of ['chat','language','long','again']){
      const r=cli.requests.find(x=>x.case===depth+'-'+task)
      const ref=cli.requests.find(x=>x.case==='plain-'+task)
      assert(r.proposed>0 && r.text===ref.text && r.prompt===ref.prompt)
    }
  }
  save('cli',cli)
}
if(fs.existsSync(base+'/reverse/stock-bf16.jsonl')){
  const rows=[],logs={}
  const arms=['stock-bf16','max-bf16','native-bf16','mtp3-compact-bf16']
  for(const block of ['forward','reverse']){
    const prompts=JSON.parse(read(block+'/prompts.json'))
    assert.deepEqual(prompts,inputs.held)
    const max=read(block+'/max-bf16.log'),draft=read(block+'/mtp3-compact-bf16.log')
    assert(max.includes('OverlapTextGenerationPipeline') && max.includes('gpu[0]') && max.includes('DType.bfloat16'))
    assert(draft.includes('LAB_CATCHUP rows=4') && draft.includes('LAB_SHORTLIST source=MTL0_Mapped enabled=1 max=65536'))
    logs[block]=[...max.matchAll(/^.*(?:pipeline +: OverlapTextGenerationPipeline|devices +: gpu\[0\]|cache_dtype +: DType.bfloat16).*$/gm)].map(m=>m[0])
    for(const arm of block==='forward'?arms:arms.toReversed()){
      const list=lines(block+'/'+arm+'.jsonl')
      assert.deepEqual(list.map(r=>r.task),Object.keys(prompts))
      for(const r of list){
        assert.equal(r.arm,arm)
        check(r,24,prompts[r.task])
        rows.push({...r,block})
      }
    }
  }
  save('bf16',{rows,logs,...describe(rows,arms.slice(0,3)),
    forward:describe(rows.slice(0,16),arms.slice(0,3)),reverse:describe(rows.slice(16),arms.slice(0,3))})
}
fs.writeFileSync(out+'/requests.jsonl',raw.map(r=>JSON.stringify(r)).join('\n')+'\n')
