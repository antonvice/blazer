// Compare the same trained weights with shutdown enabled, disabled, and no drafts.
// The first three post-pause prompts rotate the order. Timings stay out of the trial.
import {readFileSync,writeFileSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const d='.cache/affine-smart/',out=process.argv[2]?process.argv[2]+'/':d
const read=f=>readFileSync(f,'utf8'),prompts=JSON.parse(read(d+'prompts.json'))
const hash=x=>createHash('sha256').update(JSON.stringify(x)).digest('hex')
const cases=read(out+'chats.jsonl').trim().split('\n').map(JSON.parse).filter(t=>t.block===2&&t.arm==='adaptive')
assert.equal(cases.length,3)
const order=['adaptive','ordinary','always']
const jobs=cases.flatMap(({index,limit},i)=>order.map((_,j)=>({index,limit,policy:order[(i+j)%3]})))
const input=[{prompt:'<|im_start|>user\nWhy is the sky blue?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',limit:12},
  ...jobs.map(({index,limit,policy})=>({prompt:'<|im_start|>user\n'+prompts[index]+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',limit,policy}))]
  .map(t=>JSON.stringify(t)).join('\n')+'\n'
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_')))
const variant=process.argv[3]==='late'?'late/':''
const run=spawnSync(d+variant+'check',{input,encoding:'utf8',env:{...env,LAB_MLX:'.cache/bench001/mlx4'}})
assert.equal(run.status,0,run.stderr)
const rows=run.stdout.trim().split('\n').map(JSON.parse)
assert.equal(rows.length,10)
const stats=rows.slice(1).map((r,i)=>{
  const job=jobs[i],base=cases.find(t=>t.index===job.index)
  assert(!r.error,r.error)
  assert.equal(hash(r.ids),base.ids)
  assert.deepEqual(r.tokens,base.tokens)
  assert.equal(r.mtp.attempts===0,job.policy==='ordinary')
  if(job.policy==='always')assert.equal(r.mtp.stop_after,0)
  return {...job,n:r.tokens.length,tokenHash:hash(r.tokens),ms:r.ms,first:r.ttft_ms,
    tps:1000*(r.tokens.length-1)/(r.ms-r.ttft_ms),...r.mtp}
})
writeFileSync(out+variant+'check.jsonl',stats.map(r=>JSON.stringify(r)).join('\n')+'\n')
console.table(stats.map(({limit,policy,n,tps,stop_after})=>({limit,policy,n,tps:tps.toFixed(2),stop_after})))
