import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {median,sum,interval} from './step_stats.mjs'
const [d,out]=process.argv.slice(2)
const read=file=>readFileSync(file,'utf8')
const sha=s=>createHash('sha256').update(s).digest('hex')
const rows=read(d+'/requests.jsonl').trim().split('\n').map(x=>JSON.parse(x))
const prompts=JSON.parse(read(d+'/prompts.json'))
const names=Object.keys(prompts)
assert.deepEqual(names,Object.keys(JSON.parse(read('results/step/fresh-sources.json')).ids))
assert.equal(rows.length,32)
for(const r of rows){
  assert(r.prompt_length_match && r.input==='ids' && r.prompt_tokens===prompts[r.task].tokens.length)
  assert(r.timings.cache_n===0 && !r.timings.draft_n && r.output_tokens<=128 && r.output_tokens>1)
  assert.equal(sha(r.text),r.sha256)
  delete r.text
  delete r.ids
}
const pairs=[]
const byChat=names.map(task=>{
  const [a,b]=[1,2].map(round=>{
    const rr=rows.filter(r=>r.task===task&&r.round===round)
    assert.deepEqual(rr.map(x=>x.arm).sort(),['mojo-q4','stock-q4'])
    const stock=rr.find(x=>x.arm==='stock-q4'),mojo=rr.find(x=>x.arm==='mojo-q4')
    const p={task,round,stockFirst:stock===rr[0],saved:100*(1-mojo.ms/stock.ms),
      rate:100*(mojo.decode_tps/stock.decode_tps-1),same:stock.sha256===mojo.sha256,
      output:[stock.output_tokens,mojo.output_tokens],full:stock.output_tokens===128&&mojo.output_tokens===128}
    pairs.push(p)
    return p
  })
  assert.notEqual(a.stockFirst,b.stockFirst)
  return {task,saved:(a.saved+b.saved)/2,rate:(a.rate+b.rate)/2,both:a.saved>0&&b.saved>0,
    first:a.saved,second:b.saved,full:a.full&&b.full,exact:a.same&&b.same}
})
const metrics=['stock-q4','mojo-q4'].map(arm=>{
  const rr=rows.filter(r=>r.arm===arm)
  return {arm,seconds:sum(rr,r=>r.ms)/1e3,first:median(rr.map(r=>r.ttft_ms)),
    ms:median(rr.map(r=>r.ms)),decode:1e3*sum(rr,r=>r.output_tokens-1)/sum(rr,r=>r.ms-r.ttft_ms)}
})
const summary={saved:median(byChat.map(r=>r.saved)),winPairs:pairs.filter(r=>r.saved>0).length,
  interval:interval(byChat),alwaysTen:byChat.filter(r=>Math.min(r.first,r.second)>=10).length,
  winChats:byChat.filter(r=>r.saved>0).length,both:byChat.filter(r=>r.both).length,ten:byChat.filter(r=>r.saved>=10).length,
  decode:median(byChat.map(r=>r.rate)),exact:pairs.filter(r=>r.same).length,full:pairs.filter(r=>r.full).length,
  fullSaved:median(byChat.filter(r=>r.full).map(r=>r.saved)),exactSaved:median(byChat.filter(r=>r.exact).map(r=>r.saved)),
  byOrder:[true,false].map(v=>median(pairs.filter(p=>p.stockFirst===v).map(p=>p.saved)))}
console.log({summary,metrics})
writeFileSync(out+'/fresh-requests.jsonl',rows.map(v=>JSON.stringify(v)).join('\n')+'\n')
writeFileSync(out+'/fresh.json',JSON.stringify({sha256:sha(read(d+'/prompts.json')),metrics,summary,byChat,pairs},null,2)+'\n')
