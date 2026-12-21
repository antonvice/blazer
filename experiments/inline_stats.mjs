// Paired whole requests and full target passes. Never pool steps as independent runs.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out,...blocks]=process.argv.slice(2)
assert(blocks.length)
const read=f=>fs.readFileSync(base+'/'+f,'utf8')
const save=(file,data)=>fs.writeFileSync(out+'/'+file,JSON.stringify(data,null,2)+'\n')
const sum=a=>a.reduce((s,v)=>s+v,0)
function med(a){
  assert(a.length && a.every(Number.isFinite))
  const v=a.toSorted((x,y)=>x-y)
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
const cmp=(a,b,higherWins=false)=>{
  const changes=a.map((x,i)=>100*(x/b[i]-1))
  return {pct:med(changes),wins:changes.filter(v=>higherWins?v>0:v<0).length,changes}
}
function timeline(log,rows){
  const steps=[]
  let next=false
  for (const m of log.matchAll(/LAB_STAGE (\[[0-9,-]+\])/g)){
    const [prompt,n,accepted,draft,target,trim,total]=JSON.parse(m[1])
    if(prompt){ next=true;continue }
    if(next){steps.push([]);next=false}
    assert([1,2].includes(n) && (n===1?accepted===-1:[0,1].includes(accepted)))
    assert(target>0 && total>=target+trim+draft)
    steps.at(-1).push({n,accepted,draft,target,trim,total})
  }
  assert.equal(steps.length,13)
  const warm=steps.shift()
  assert.equal(sum(warm.map(t=>1+Math.max(0,t.accepted))),7)
  rows.forEach((r,i)=>{
    const s=steps[i], v=s.filter(t=>t.n===2)
    assert.equal(v.length,r.timings.draft_n)
    assert.equal(sum(v.map(t=>t.accepted)),r.timings.draft_n_accepted)
    assert.equal(s.length+r.timings.draft_n_accepted,r.output_tokens-1)
  })
  return {warm,steps}
}
const summary={},prompts={},raw=[],traces={},markers={}
fs.mkdirSync(out,{recursive:true})
for(const name of blocks){
  const data=read(name+'/requests.jsonl').trim().split('\n').map(JSON.parse)
  const p=prompts[name]=JSON.parse(read(name+'/prompts.json'))
  assert.equal(data.length,36)
  const cap=data[0].output_tokens
  const arms=Object.groupBy(data,r=>r.arm)
  const mtp=!!arms['mtp1-mojo-q4']
  const labels=mtp?['stock-q4','mtp1-small-q4','mtp1-mojo-q4']:['stock-q4','native-q4','mojo-q4']
  assert.deepEqual(Object.keys(arms).sort(),labels.toSorted())
  const expected=Object.keys(p).flatMap(t=>[1,2,3].map(i=>t+'-'+i)).sort()
  for(const task of Object.keys(p)){
    const rows=data.filter(r=>r.task===task)
    for(let i=0;i<3;i++) assert.deepEqual(rows.filter((r,j)=>j%3===i).map(r=>r.arm).sort(),labels.toSorted())
  }
  for(const r of data){
    assert.equal(createHash('sha256').update(r.text).digest('hex'),r.sha256)
    assert(r.text.length && r.finish==='length' && r.output_tokens===cap && cap>1)
    assert(r.prompt_length_match && p[r.task].tokens.length===r.prompt_tokens && r.timings.cache_n===0)
    assert(r.ms>r.ttft_ms && r.ttft_ms>0 && Math.abs(r.decode_tps-(cap-1)*1000/(r.ms-r.ttft_ms))<1e-7)
    raw.push({...r,block:name})
  }
  const block=summary[name]={cap,arms:{},pairs:{}}
  const steps=traces[name]={}
  for(const arm of labels){
    const a=arms[arm]
    const key=x=>x.task+'-'+x.round
    assert.deepEqual(a.map(key).sort(),expected)
    assert.deepEqual(a.map(key),arms[labels[0]].map(key))
    const log=read(name+'/'+arm+'.log')
    const hits=[...log.matchAll(/LAB_AIR dispatch blk\.(\d+)\.ffn_gate\.weight blk\.(\d+)\.ffn_up\.weight ffn_swiglu-(\d+)/g)]
    if(arm!==labels[2]) assert.equal(hits.length,0)
    else {
      assert(!log.includes('LAB_AIR unavailable'))
      assert(hits.every(x=>x[1]===x[2] && x[2]===x[3]))
      const byLayer=Object.groupBy(hits,x=>x[1])
      markers[name]=Object.values(byLayer).map(x=>x[0][0])
      block.hits=Object.fromEntries(Object.entries(byLayer).map(([k,x])=>[k,x.length]))
      // The first timing build logged only the first 32 calls, including the draft head.
      const clipped=name==='chat' && hits.length===32 && block.hits[32]===1
      block.clipped=clipped
      for(let i=0;i<(clipped?31:32);i++) assert(block.hits[i]>0)
    }
    const s=block.arms[arm]={ms:med(a.map(x=>x.ms)),first:med(a.map(x=>x.ttft_ms)),tps:med(a.map(x=>x.decode_tps))}
    if(arm.startsWith('mtp1')){
      const t=timeline(log,a)
      steps[arm]=t.steps
      s.proposed=sum(a.map(x=>x.timings.draft_n))
      s.accepted=sum(a.map(x=>x.timings.draft_n_accepted))
      s.verify_ms=t.steps.map(v=>med(v.filter(x=>x.n===2).map(x=>x.target))/1000)
      s.verification=med(s.verify_ms)
      s.draft_ms=med(t.steps.flat().filter(x=>x.n===2).map(x=>x.draft))/1000
      if(arm===labels[2] && !block.clipped) for(let i=0;i<32;i++)
        assert.equal(block.hits[i],s.proposed+t.warm.filter(x=>x.n===2).length)
    }
  }
  const [stock,baseline,mojo]=labels
  const order=arms[stock].map(({task,round})=>({task,round}))
  block.order=order
  for(const [candidate,ref] of [[baseline,stock],[mojo,stock],[mojo,baseline]]){
    const a=arms[candidate],b=arms[ref]
    const compare=k=>cmp(a.map(r=>r[k]),b.map(r=>r[k]),k==='decode_tps')
    const time=compare('ms')
    const tasks=Object.fromEntries(Object.keys(p).map(t=>[t,med(time.changes.filter((v,i)=>a[i].task===t))]))
    const matches=a.filter((r,i)=>r.text===b[i].text).length
    const pair=block.pairs[candidate+'_vs_'+ref]={time,tasks,first:compare('ttft_ms'),tps:compare('decode_tps'),matches,
      pass:matches===12 && time.wins>=10 && Object.values(tasks).every(t=>t<0)}
    if(mtp && ref===baseline){
      const signature=t=>t.map(r=>r.map(x=>x.accepted))
      assert.deepEqual(signature(steps[candidate]),signature(steps[ref]))
      pair.verify=cmp(block.arms[candidate].verify_ms,block.arms[ref].verify_ms)
    }
    console.log(name,candidate,ref,'time %',time.pct.toFixed(2),time.wins,'matches',matches,
      ...(pair.verify?['verify %',pair.verify.pct.toFixed(2),pair.verify.wins]:[]))
  }
}
if(prompts.chat1) assert.deepEqual(prompts.chat,prompts.chat1)
if(prompts.held1) assert.deepEqual(prompts.held,prompts.held1)
save('summary.json',summary)
save('inputs.json',prompts)
save('stages-us.json',traces)
save('layers.json',markers)
fs.writeFileSync(out+'/requests.jsonl',raw.map(r=>JSON.stringify(r)+'\n').join(''))
