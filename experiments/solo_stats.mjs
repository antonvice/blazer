// The experimental unit is a conversation, with all repeats kept together.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync} from 'node:fs'
const [label,base,out]=process.argv.slice(2)
assert(['bf','q4'].includes(label))
const read=p=>readFileSync(p,'utf8')
const json=p=>JSON.parse(read(p))
const save=(name,body)=>writeFileSync(out+'/'+label+'-'+name,body+'\n')
const prompts=json('.cache/solo/render/prompts.json')
const sha=s=>createHash('sha256').update(s).digest('hex')
assert.equal(sha(read('.cache/solo/chats.json')),json('results/solo/sources.json').sha256)
const tasks=Object.keys(prompts)
assert.equal(tasks.length,16)
assert.deepEqual(tasks,Object.keys(json('results/solo/sources.json').sources))
const bf=label==='bf',rounds=bf?1:3
const engines=bf?['max-bf16','native-bf16']:['stock-q4','native-q4','mojo-q4']
const files=bf?['0/max-bf16','0/native-bf16','1/native-bf16','1/max-bf16']:['requests']
const rows=files.flatMap(f=>read(base+'/'+f+'.jsonl').trim().split('\n').map(line=>JSON.parse(line)))
assert.equal(rows.length,rounds*engines.length*tasks.length)
for(const r of rows){
  assert(r.prompt_length_match && r.input==='ids' && r.prompt_tokens===prompts[r.task].tokens.length)
  if(r.arm.startsWith('max'))assert.equal(r.prompt_ids_match,true)
  else assert(r.timings.cache_n===0 && !r.timings.draft_n)
  assert(r.ms>r.ttft_ms && r.ttft_ms>0 && r.decode_tps>0 && r.output_tokens>1 && r.output_tokens<=64)
  assert.equal(sha(r.text),r.sha256)
  delete r.text
  delete r.ids
}
const median=a=>{
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
function interval(values){
  let seed=237103
  const samples=Array.from({length:10000},()=>median(values.map(()=>{
    seed=(Math.imul(1664525,seed)+1013904223)>>>0
    return values[Math.floor(seed/4294967296*values.length)]
  }))).sort((a,b)=>a-b)
  return [samples[249],samples[9749]]
}
const sum=(a,f)=>a.reduce((s,x)=>s+f(x),0)
const metrics=Object.fromEntries(engines.map(engine=>{
  const rr=rows.filter(r=>r.arm===engine)
  return [engine,{n:rr.length,ms:median(rr.map(r=>r.ms)),totalSec:sum(rr,r=>r.ms)/1e3,
    first:median(rr.map(r=>r.ttft_ms)),decode:sum(rr,r=>r.output_tokens-1)*1000/sum(rr,r=>r.ms-r.ttft_ms),
    full:rr.filter(r=>r.output_tokens===64).length}]
}))
function compare(a,b){
  const pairs=[]
  for(const task of tasks){
    const all=rows.filter(r=>r.task===task)
    const positions=[]
    for(let round=1;round<=rounds;round++){
      const rr=all.filter(r=>r.round===round)
      const order=rr.map(r=>r.arm)
      assert.deepEqual(order.toSorted(),engines.toSorted())
      positions.push(order.indexOf(a))
      const x=rr[order.indexOf(a)],y=rr[order.indexOf(b)]
      pairs.push({task,round,full:x.output_tokens===64&&y.output_tokens===64,match:x.sha256===y.sha256,
        saved:100*(1-x.ms/y.ms),decode:100*(x.decode_tps/y.decode_tps-1),first:100*(1-x.ttft_ms/y.ttft_ms)})
    }
    if(!bf)assert.deepEqual(positions.sort(),[0,1,2])
  }
  const byChat=tasks.map(task=>{
    const p=pairs.filter(r=>r.task===task)
    return {task,saved:median(p.map(r=>r.saved)),decode:median(p.map(r=>r.decode)),
      first:median(p.map(r=>r.first)),lo:Math.min(...p.map(r=>r.saved)),hi:Math.max(...p.map(r=>r.saved))}
  })
  const total=list=>({wins:list.filter(r=>r.saved>0).length,ten:list.filter(r=>r.saved>=10).length,
    decodeTen:list.filter(r=>r.decode>=10).length})
  const fixed=pairs.filter(r=>r.full)
  const same=pairs.filter(r=>r.match)
  const summary={a,b,saved:median(byChat.map(r=>r.saved)),interval:interval(byChat.map(r=>r.saved)),
    decode:median(byChat.map(r=>r.decode)),first:median(byChat.map(r=>r.first)),
    fixed:fixed.length,exact:same.length,exactSaved:same.length?median(same.map(r=>r.saved)):null,
    chats:total(byChat),requests:total(pairs),alwaysTen:byChat.filter(r=>r.lo>=10).length}
  console.log(summary)
  return {summary,byChat,pairs}
}
const comparisons=[compare(engines.at(-1),engines[0])]
if(!bf)comparisons.push(compare(engines[2],engines[1]),compare(engines[1],engines[0]))
console.table(metrics)
save('requests.jsonl',rows.map(x=>JSON.stringify(x)).join('\n'))
save('summary.json',JSON.stringify({metrics,comparisons,inputsSha256:sha(read('.cache/solo/render/prompts.json'))},null,2))
