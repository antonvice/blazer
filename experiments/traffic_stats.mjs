// One request per observation. Retain the stages for inspecting the causes.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out,...blocks]=process.argv.slice(2)
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
const save=(f,d)=>fs.writeFileSync(out+'/'+f,JSON.stringify(d,null,2)+'\n')
const sum=a=>a.reduce((x,y)=>x+y,0)
const med=a=>{
  assert(a.length && a.every(Number.isFinite))
  const v=a.toSorted((a,b)=>a-b)
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
const stock='stock-q4',tuned='stock-fresh-q4',full='mtp1-small-q4',
  fresh='mtp1-fresh-q4',short='mtp1-short-q4',kv='mtp1-kv-q4'
const q6='mtp1-q6-q4',early='mtp1-early-q4',gdn='mtp1-gdn-q4',batch='mtp1-batch-q4',noflash='mtp1-nofa-q4'
const tests={chat:[stock,full,tuned,fresh],held:[tuned,full,fresh,short],
  final:[tuned,fresh,short,kv],repeat:[tuned,fresh,short,kv],live:[tuned,kv],
  latency:[kv,gdn,batch,noflash],latency2:[kv,gdn,batch,noflash],batch128:[kv,batch]}
const caps={chat:24,held:24,final:24,repeat:32,live:64,latency:4,latency2:4,batch128:32}
const summary={},raw=[],stages={},inputs={}
fs.mkdirSync(out,{recursive:true})
function attach(block,arm,rows){
  const log=read(block+'/'+arm+'.log')
  if(arm===short || arm===kv) assert(log.includes('LAB_SHORTLIST source=MTL0_Mapped enabled=1 max=65536'))
  if(arm===kv) assert(log.includes('LAB_CATCHUP rows=2\n'))
  const groups=[]
  let prev=0
  for(const step of read(block+'/'+arm+'.stages').split('\n').map(JSON.parse)){
    const [prompt,n,a,d,t,trim,total]=step
    if(prompt&&!prev) groups.push([])
    assert(n>0 && total>=d+t+trim && (prompt || (n===2?[0,1].includes(a):n===1 && a===-1)))
    groups.at(-1).push(step)
    prev=prompt
  }
  assert.equal(groups.length,rows.length+1)
  const fill=[...log.matchAll(/LAB_FILL (early|normal) (\d+)/g)]
  if([q6,early,gdn,batch,noflash].includes(arm)||fill.length){
    assert.equal(fill.length,groups.length)
    assert(fill.every(m=>m[1]===(arm===early?'early':'normal')))
    const calls=(log.match(/LAB_Q6 four token_embd\.weight result_output/g)??[]).length
    assert.equal(calls,[q6,early].includes(arm)?groups.flat().filter(t=>!t[0]&&t[1]===2).length:0)
    assert(!log.includes('LAB_AIR unavailable'))
    assert(log.includes('LAB_CATCHUP rows=2\n') && log.includes('LAB_SHORTLIST source=MTL0_Mapped enabled=1 max=65536'))
  }
  stages[block][arm]=groups
  const tokens=g=>sum(g.filter(x=>!x[0]).map(x=>1+Math.max(0,x[2])))
  assert.equal(tokens(groups[0]),7)
  for(const [i,r] of rows.entries()){
    const g=groups[i+1]
    const p=g.filter(x=>x[0]),v=g.filter(x=>!x[0]&&x[1]===2)
    assert.deepEqual(p.map(x=>x[1]),arm===full?[r.prompt_tokens-4,4]:[r.prompt_tokens])
    assert.equal(tokens(g),r.output_tokens-1)
    assert.equal(v.length,r.timings.draft_n)
    assert.equal(sum(v.map(x=>x[2])),r.timings.draft_n_accepted)
    r.pattern=g.filter(x=>!x[0]).map(x=>x[2])
    r.draft=med(v.map(x=>x[3]))/1000
    r.verify=med(v.map(x=>x[4]))/1000
    r.prefill=sum(p.map(x=>x[6]))/1000
    if(fill.length){
      r.fill=Number(fill[i+1][2])/1000
      r.targetPrompt=p[0][4]/1000
      r.tail=r.ttft_ms-r.targetPrompt
    }
  }
  return (log.match(/drafting with the full head/g)??[]).length
}
assert(blocks.length>0)
for(const name of blocks){
  const data=read(name+'/requests.jsonl').split('\n').map(JSON.parse)
  const p=inputs[name]=JSON.parse(read(name+'/prompts.json'))
  const arms=Object.groupBy(data,r=>r.arm)
  const labels=arms[q6]?[tuned,kv,q6,early]:tests[name]
  assert.deepEqual(Object.keys(arms).sort(),labels.toSorted())
  const n=labels.length, rounds=name==='batch128'?4:n
  assert.equal(data.length,4*n*rounds)
  const cap=arms[q6]&&name==='held'?32:caps[name]
  const tasks=Object.keys(p)
  assert.equal(tasks.length,4)
  for(const task of tasks) {
    const a=data.filter(x=>x.task===task)
    for(let start=0;start<a.length;start+=n*n){
      const rotation=a.slice(start,start+n*n)
      for(let i=0;i<n;i++)assert.deepEqual(rotation.filter((_,j)=>j%n===i).map(x=>x.arm).sort(),labels.toSorted())
    }
  }
  for(const r of data){
    assert.equal(createHash('sha256').update(r.text).digest('hex'),r.sha256)
    assert(r.text && r.timings.cache_n===0 && r.output_tokens>1)
    assert((r.finish==='length' && cap===r.output_tokens)||(['live','batch128'].includes(name) && r.finish==='stop' && r.output_tokens<=cap))
    assert(r.prompt_length_match && r.prompt_tokens===p[r.task].tokens.length)
    assert(r.ms>r.ttft_ms && r.ttft_ms>0 && Math.abs((r.output_tokens-1)*1000/(r.ms-r.ttft_ms)-r.decode_tps)<1e-7)
    r.block=name
  }
  raw.push(...data)
  stages[name]={}
  const b=summary[name]={cap,arms:{},pairs:{}}
  const key=r=>r.task+'-'+r.round
  const reference=arms[tuned]??arms[kv]
  assert.deepEqual(reference.map(key).sort(),tasks.flatMap(t=>Array.from({length:rounds},(_,i)=>t+'-'+(1+i))).sort())
  for(const arm of labels){
    const a=arms[arm]
    assert.deepEqual(a.map(key),reference.map(key))
    const m=b.arms[arm]={}
    if(arm.startsWith('mtp')){
      if(name==='live'){
        const log=read(name+'/'+arm+'.log')
        assert(!log.includes('LAB_STAGE') && log.includes('LAB_CATCHUP rows=2'))
        m.events=[...log.matchAll(/\d+ of \d+ (?:prompt|generated) tokens outside the draft head subset, drafting with the full head/g)].map(x=>x[0])
        m.fallback=m.events.length
        assert(a.every(r=>r.timings.draft_n>0))
      }else m.fallback=attach(name,arm,a)
      m.proposed=sum(a.map(r=>r.timings.draft_n))
      m.accepted=sum(a.map(r=>r.timings.draft_n_accepted))
    }
    for(const k of ['ttft_ms','ms','decode_tps','draft','verify','prefill','targetPrompt','fill','tail'])if(k in a[0])m[k]=med(a.map(r=>r[k]))
  }
  for(const [candidate,ref] of [[tuned,stock],[fresh,full],[fresh,tuned],[short,fresh],[short,tuned],[kv,short],[kv,fresh],[kv,tuned],
      [q6,kv],[q6,tuned],[early,q6],[early,kv],[early,tuned],[gdn,kv],[batch,kv],[noflash,kv]]){
    const a=arms[candidate],c=arms[ref]
    if(!a||!c)continue
    const matches=a.filter((r,i)=>r.text===c[i].text && r.output_tokens===c[i].output_tokens && r.finish===c[i].finish).length
    const pair=b.pairs[candidate+'_vs_'+ref]={matches}
    if(c[0].pattern){
      pair.sameDecisions=a.filter((r,i)=>r.pattern.join()===c[i].pattern.join()).length
      if(candidate===fresh||ref===short||candidate===q6||candidate===early)assert.equal(pair.sameDecisions,a.length)
    }
    for(const k of ['ttft_ms','ms','decode_tps','draft','verify','prefill','targetPrompt']){
      if(!(k in c[0]))continue
      const changes=a.map((r,i)=>100*(r[k]/c[i][k]-1))
      const wins=changes.filter(x=>k==='decode_tps'?x>0:x<0).length
      pair[k]={pct:med(changes),wins,changes}
    }
    if('tail' in c[0])pair.tail_ms=med(a.map((r,i)=>r.tail-c[i].tail))
    pair.byTask=Object.fromEntries(tasks.map(t=>[t,med(pair.ms.changes.filter((v,i)=>a[i].task===t))]))
    pair.pass=matches===a.length && pair.ms.wins>=Math.ceil(a.length*10/12) && Object.values(pair.byTask).every(v=>v<0)
    console.log(name,candidate,ref,'matches',matches,...['ttft_ms','ms','decode_tps','draft'].filter(k=>pair[k]).map(k=>k+' '+pair[k].pct.toFixed(2)+'% '+pair[k].wins))
  }
}
if(inputs.final)assert.deepEqual(inputs.chat,inputs.final)
if(inputs.repeat)assert.deepEqual(inputs.held,inputs.repeat)
if(inputs.latency2 && summary.held?.arms[q6]){
  assert.deepEqual(inputs.chat,inputs.latency)
  assert.deepEqual(inputs.held,inputs.latency2)
  const combined={}
  for(const group of [['chat','held'],['latency','latency2']]){
    for(const key of Object.keys(summary[group[0]].pairs)){
      const pairs=group.map(name=>summary[name].pairs[key])
      const tasks=group.flatMap(name=>raw.filter(r=>r.block===name&&r.arm===key.split('_vs_')[0]).map(r=>r.task))
      const unique=[...new Set(tasks)]
      assert.equal(unique.length,8)
      const result=combined[key]={matches:sum(pairs.map(p=>p.matches)),pass:pairs.every(p=>p.pass)}
      for(const k of ['ms','ttft_ms','decode_tps','verify','targetPrompt']){
        if(!pairs[0][k])continue
        const values=pairs.flatMap(p=>p[k].changes)
        assert.equal(values.length,tasks.length)
        const omit=unique.map(t=>med(values.filter((_,i)=>tasks[i]!==t)))
        result[k]={pct:med(values),wins:sum(pairs.map(p=>p[k].wins)),omitRange:[Math.min(...omit),Math.max(...omit)],
          byTask:Object.fromEntries(unique.map(t=>[t,med(values.filter((_,i)=>tasks[i]===t))]))}
      }
    }
  }
  save('combined.json',combined)
}
// Four repetitions of one prompt travel together when checking sensitivity.
if(inputs.final && inputs.repeat){
  const combined={}
  for(const ref of [tuned,fresh,short]){
    const rows=['final','repeat'].flatMap(name=>{
      const p=summary[name].pairs[kv+'_vs_'+ref]
      return raw.filter(r=>r.block===name&&r.arm===kv).map((r,i)=>({
        task:r.task,time:p.ms.changes[i],first:p.ttft_ms.changes[i],rate:p.decode_tps.changes[i]}))
    })
    const tasks=[...new Set(rows.map(r=>r.task))]
    assert.equal(tasks.length,8)
    const times=rows.map(r=>r.time)
    combined[ref]={median_time_pct:med(times),wins:times.filter(x=>x<0).length,
      median_first_pct:med(rows.map(r=>r.first)),median_rate_pct:med(rows.map(r=>r.rate)),
      omit_task: Object.fromEntries(tasks.map(t=>[t,med(rows.filter(r=>r.task!==t).map(r=>r.time))]))}
  }
  save('sensitivity.json',combined)
}
save('summary.json',summary)
save('inputs.json',inputs)
save('stages.json',stages)
fs.writeFileSync(out+'/requests.jsonl',raw.map(r=>JSON.stringify(r)).join('\n')+'\n')
