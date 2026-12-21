import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [dir,out]=process.argv.slice(2)
const inputs=JSON.parse(fs.readFileSync(out+'/inputs.json'))
const tasks=Object.keys(inputs).filter(t=>t.endsWith('_chat'))
assert.equal(tasks.length,10)
const pairs=[],rows=[]
const sum=a=>a.reduce((x,y)=>x+y,0)
const median=a=>{const v=a.toSorted((x,y)=>x-y);return (v[(v.length-1)>>1]+v[v.length>>1])/2}
for(const block of [0,1]){
  const read=f=>fs.readFileSync(dir+'/'+block+'/'+f,'utf8').trim()
  const expected=tasks.slice(block*5,block*5+5)
  assert.deepEqual(JSON.parse(read('prompts.json')),Object.fromEntries(expected.map(t=>[t,inputs[t]])))
  const [max,lab]=['max-bf16','mtp3-smart-bf16'].map(a=>{
    const data=read(a+'.jsonl').split('\n').map(JSON.parse)
    assert.deepEqual(data.map(r=>r.task),expected)
    for(const r of data){
      assert(r.input==='ids' && r.prompt_length_match && r.prompt_tokens===inputs[r.task].tokens.length)
      assert.equal(r.arm,a)
      assert.equal(r.sha256,createHash('sha256').update(r.text).digest('hex'))
      assert(r.ttft_ms>0 && r.ms>r.ttft_ms && r.output_tokens===128 && r.finish==='length')
      assert(Math.abs(127000/(r.ms-r.ttft_ms)-r.decode_tps)<1e-7)
      if(a==='max-bf16')assert(r.prompt_ids_match && r.ids.length===128)
      else {
        assert(r.timings.cache_n===0 && r.timings.draft_n>0)
        r.arm='mtp3-spread-bf16'
      }
      r.block=block
      rows.push(r)
    }
    return data
  })
  const log=read('mtp3-smart-bf16.log').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(2)
  assert.equal(log.length,5)
  lab.forEach((r,i)=>{
    const seq=tag=>[...log[i].matchAll(new RegExp('\\bLAB_'+tag+' (\\[[0-9,-]+\\])','g'))].map(m=>JSON.parse(m[1]))
    const [prompt,...steps]=seq('STAGE')
    assert(prompt[0] && prompt[1]===r.prompt_tokens && log[i].includes('LAB_FILL early'))
    assert.deepEqual(steps.slice(0,9).map(s=>s[1]),[4,4,1,4,4,1,4,4,1])
    assert.equal(steps.length+r.timings.draft_n_accepted,127)
    assert.equal(sum(steps.map(s=>s[1]-1)),r.timings.draft_n)
    r.prices=seq('PRICE')
    const b=max[i]
    pairs.push({task:r.task,block,exact:r.sha256===b.sha256,first:100*(1-r.ttft_ms/b.ttft_ms),
                decode:100*(r.decode_tps/b.decode_tps-1),saved:100*(1-r.ms/b.ms)})
  })
}
const results={pairs,rows,exact:pairs.filter(p=>p.exact).length}
for(const key of ['saved','first','decode']){
  const v=pairs.map(p=>p[key])
  results[key]={median:median(v),wins:v.filter(x=>x>0).length}
}
for(const [key,group] of Object.entries(Object.groupBy(rows,r=>r.arm))){
  results[key]={pooled:127000*group.length/sum(group.map(r=>r.ms-r.ttft_ms)),total:sum(group.map(r=>r.ms)),
                ttft:median(group.map(r=>r.ttft_ms))}
}
fs.writeFileSync(out+'/bf16.json',JSON.stringify(results,null,2)+'\n')
console.log(results.saved,results.first,results.decode,results.exact,'matches')
