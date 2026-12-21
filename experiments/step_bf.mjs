// Pool two paired observations per prompt, giving each engine both start positions.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,sum,interval} from './step_stats.mjs'
const out=process.argv[2]
const read=(d,f)=>readFileSync(d+'/'+f,'utf8').trim()
const files=['results/solo',out]
const blocks=files.map(dir=>JSON.parse(read(dir,'bf-summary.json')))
assert.equal(blocks[0].inputsSha256,blocks[1].inputsSha256)
const rows=files.map(dir=>read(dir,'bf-requests.jsonl').split('\n').map(r=>JSON.parse(r)))
const mean=a=>sum(a,x=>x)/a.length
const byChat=blocks[0].comparisons[0].pairs.map((r,i)=>{
  const b=blocks[1].comparisons[0].pairs[i]
  assert.equal(b.task,r.task)
  assert(r.full && b.full)
  const [first,second]=i<8?[r,b]:[b,r]
  return {task:r.task,maxFirst:first.saved,nativeFirst:second.saved,round1:r.saved,round2:b.saved,
    saved:mean([r.saved,b.saved]),gain:mean([r.decode,b.decode]),exact:Number(r.match)+Number(b.match)}
})
const pooled=['max-bf16','native-bf16'].map(arm=>{
  const rr=rows.flat().filter(r=>r.arm===arm)
  assert.equal(rr.length,32)
  return {arm,first:median(rr.map(r=>r.ttft_ms)),ms:median(rr.map(r=>r.ms)),seconds:sum(rr,r=>r.ms)*.001,
    decode:sum(rr,r=>r.output_tokens-1)*1000/sum(rr,r=>r.ms-r.ttft_ms),
    stable:byChat.filter(p=>new Set(rr.filter(x=>x.task===p.task).map(x=>x.sha256)).size===1).length}
})
const summary={saved:median(byChat.map(r=>r.saved)),maxFirst:median(byChat.map(r=>r.maxFirst)),
  interval:interval(byChat),exactSaved:median(byChat.filter(r=>r.exact===2).map(r=>r.saved)),
  nativeFirst:median(byChat.map(r=>r.nativeFirst)),both:byChat.filter(r=>Math.min(r.round1,r.round2)>0).length,
  exact:sum(byChat,r=>r.exact),ten:byChat.filter(r=>r.saved>=10).length}
console.log({summary,pooled})
writeFileSync(out+'/bf-repeat.json',JSON.stringify({summary,pooled,byChat},null,2)+'\n')
