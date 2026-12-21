import {readFileSync,writeFileSync,mkdtempSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const dir='.cache/affine-decode/',out=mkdtempSync(dir+'cal-')
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_')))
const tasks=readFileSync(dir+'jobs','utf8').trim().split('\n').map(JSON.parse)
const jobs=[{...tasks[0],limit:4},...tasks]
const input=jobs.map(x=>JSON.stringify(x)).join('\n')+'\n'
const arms=['old','fast','both','overlap']
const hash=s=>createHash('sha256').update(s).digest('hex')
let known,records=[]
for(const arm of arms){
  const log=out+'/'+arm
  const r=spawnSync(arm==='old'?'.cache/affine-tile/worker':dir+'worker',[],{input,encoding:'utf8',env:{...env,
    LAB_STEP_TIMES:'1',LAB_MLX:'.cache/bench001/mlx4',LAB_FIRST_LOGITS:log,
    ...['fast','both'].includes(arm)&&{LAB_AFFINE_FAST:'1'},...['overlap','both'].includes(arm)&&{LAB_AFFINE_OVERLAP:'1'}}})
  assert.equal(r.status,0,r.stderr)
  const rows=r.stdout.trim().split('\n').map(JSON.parse)
  assert.equal(rows.length,jobs.length)
  const steps=r.stderr.split('\n').filter(x=>x.startsWith('{')).map(JSON.parse)
  const fp=hash(readFileSync(log))
  assert.equal(readFileSync(log).length,jobs.length*248320*4)
  const data=rows.map((t,i)=>{
    assert(!t.error,t.error)
    const times=steps.splice(0,t.tokens.length)
    assert.equal(times.length,t.tokens.length)
    return {arm,i,tokens:t.tokens,first:t.ttft_ms,ms:t.ms,logits:fp,
      gaps:times.slice(1).map((p,j)=>1000*(p.gpu_start-times[j].gpu_end))}
  })
  assert(!steps.length)
  const key=JSON.stringify([fp,data.map(t=>t.tokens)])
  known??=key
  console.log(out,arm,known===key,fp.slice(0,12),data.slice(1).map(t=>Math.round(t.ms-t.first)))
  records.push(...data)
  writeFileSync(out+'/cal.jsonl',records.map(r=>JSON.stringify(r)).join('\n')+'\n')
}
