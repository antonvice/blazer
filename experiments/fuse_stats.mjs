import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {median,interval,sum} from './step_stats.mjs'
const [b,out,kind]=process.argv.slice(2)
assert(['bf','q4'].includes(kind))
const bf=kind==='bf',read=f=>fs.readFileSync(f,'utf8'),sha=s=>createHash('sha256').update(s).digest('hex')
const prompts=JSON.parse(read(b+'/render/prompts.json')),tasks=Object.keys(prompts)
const sources=JSON.parse(read(out+'/sources.json'))
assert.equal(sha(read(b+'/chats.json')),sources.sha256)
assert.deepEqual(tasks,Object.keys(sources.sources))
const engines=bf?['max-bf16','native-bf16']:['stock-q4','native-q4','prior-q4','mojo-q4']
function load(f,round){
  return read(b+'/'+f+'.jsonl').trim().split('\n').map(line=>{
    const r=JSON.parse(line)
    assert(r.input==='ids'&&r.prompt_length_match&&r.prompt_tokens===prompts[r.task].tokens.length)
    assert(r.ms>r.ttft_ms&&r.ttft_ms>0&&r.decode_tps>0&&r.output_tokens>1&&r.output_tokens<=64)
    if(r.arm==='max-bf16')assert.equal(r.prompt_ids_match,true)
    else assert(r.timings.cache_n===0&&!r.timings.draft_n)
    assert.equal(r.sha256,sha(r.text))
    delete r.text
    delete r.ids
    if(round)r.round=round
    return r
  })
}
const rows=bf?[1,2].flatMap(r=>{
  const p=JSON.parse(read(b+'/bf'+r+'/prompts.json'))
  for(const task of tasks)assert.deepEqual(p[task],prompts[task])
  return (r===1?engines:engines.toReversed()).flatMap(a=>load('bf'+r+'/'+a,r))
}):load('chats/requests')
assert.equal(rows.length,engines.length*24)
const metrics=engines.map(arm=>{
  const rr=rows.filter(r=>r.arm===arm)
  return {arm,ms:median(rr.map(r=>r.ms)),first:median(rr.map(r=>r.ttft_ms)),total:sum(rr,r=>r.ms)/1000,
    decode:1000*sum(rr,r=>r.output_tokens-1)/sum(rr,r=>r.ms-r.ttft_ms),tokens:sum(rr,r=>r.output_tokens)}
})
function compare(control){
  const pairs=[]
  const byChat=tasks.map(task=>{
    const [a,b]=[1,2].map(round=>{
      const rr=rows.filter(r=>r.task===task&&r.round===round)
      assert.deepEqual(rr.map(r=>r.arm).sort(),engines.toSorted())
      const x=rr.find(r=>r.arm===engines.at(-1)),y=rr.find(r=>r.arm===control)
      const p={task,round,controlFirst:rr.indexOf(y)<rr.indexOf(x),saved:100*(1-x.ms/y.ms),
        rate:100*(x.decode_tps/y.decode_tps-1),match:x.sha256===y.sha256,full:x.output_tokens===64&&y.output_tokens===64}
      pairs.push(p)
      return p
    })
    assert.notEqual(a.controlFirst,b.controlFirst)
    return {task,saved:(a.saved+b.saved)/2,rate:(a.rate+b.rate)/2,match:a.match&&b.match,full:a.full&&b.full,
      controlFirst:a.controlFirst?a.saved:b.saved,candidateFirst:a.controlFirst?b.saved:a.saved}
  })
  const order=['controlFirst','candidateFirst'].map(k=>median(byChat.map(r=>r[k])))
  const saved=median(byChat.map(r=>r.saved)),ten=byChat.filter(r=>r.saved>=10).length
  const summary={control,saved,interval:interval(byChat),ten,order,goal:saved>=10&&ten>=10&&Math.min(...order)>=10,
    wins:pairs.filter(r=>r.saved>0).length,chatWins:byChat.filter(r=>r.saved>0).length,
    both:byChat.filter(r=>Math.min(r.controlFirst,r.candidateFirst)>0).length,
    rate:median(byChat.map(r=>r.rate)),exact:pairs.filter(r=>r.match).length,full:pairs.filter(r=>r.full).length,
    sameText:median(byChat.filter(r=>r.match).map(r=>r.saved)),fullSaved:median(byChat.filter(r=>r.full).map(r=>r.saved))}
  console.log(summary)
  return {summary,byChat,pairs}
}
const comparisons=engines.slice(0,-1).map(compare)
console.table(metrics)
fs.writeFileSync(out+'/'+kind+'-requests.jsonl',rows.map(r=>JSON.stringify(r)).join('\n')+'\n')
fs.writeFileSync(out+'/'+kind+'.json',JSON.stringify({sha256:sha(read(b+'/render/prompts.json')),metrics,comparisons},null,2)+'\n')
