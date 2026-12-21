// Serial launches. Fix the first 30 prompts, then replace only EOS before
// 128 tokens with a reserved prompt at the same cap. Preserve every row.
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {spawnSync,execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'),hash=s=>createHash('sha256').update(s).digest('hex')
const single=process.argv.includes('--late-single')
const suffix=single||process.argv.includes('--late')?'late/':''
const pressure=()=>Number(execFileSync('sysctl',['-n','kern.memorystatus_vm_pressure_level'],{encoding:'utf8'}).trim())
async function waitForMemory(){
  const start=Date.now()
  for(let i=0;;i++){
    const level=pressure()
    if(level===1)return {level,waitMs:Date.now()-start}
    if(i%12===0)console.log(new Date().toISOString(),'Waiting for normal memory pressure',level)
    await new Promise(resolve=>setTimeout(resolve,15000))
  }
}
const a='research/affine-smart/'+suffix,d='.cache/affine-smart/'+suffix,model='.cache/bench001/mlx4'
const {list,sha256}=JSON.parse(read(a+'sources.json')),data=read(d+'prompts.json'),prompts=JSON.parse(data)
assert.equal(hash(data),sha256)
const wrap=t=>'<|im_start|>user\n'+t+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
const env={...Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_'))),
  HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'}
const file=process.argv[2]??d+'chats.jsonl'
const prior=existsSync(file)?read(file).trim().split('\n').map(JSON.parse):[]
let cursor=0
// The initial three-prompt launch was interrupted. Keep it out of the single-prompt trial.
const eligible=single?list.slice(3):list
const bins=[128,256,512].map(cap=>({cap,pool:eligible.filter(x=>x.limit===cap),n:0}))
// Complete the original quota first, including any replacement prompts.
// The extension gives ten long pairs per cap even excluding the two pre-pause blocks.
let goal=10
for(let block=0;bins.some(x=>x.n<goal);block++){
  const pending=bins.filter(x=>x.n<goal)
  const jobs=(single?[pending[block%pending.length]]:pending).map(x=>x.pool.shift())
  assert(jobs.every(Boolean),'reserve exhausted')
  for(let i=0;i<block%3;i++)jobs.push(jobs.shift())
  const warm={prompt:wrap('Why is the sky blue?'),limit:12}
  const input=[warm,...jobs.map(t=>({prompt:wrap(prompts[t.index]),limit:t.limit}))].map(t=>JSON.stringify(t)).join('\n')+'\n'
  const order=block%2?['adaptive','mlx']:['mlx','adaptive']
  const pairs=[]
  for(const arm of order){
    let rows
    if(cursor<prior.length){
      rows=prior.slice(cursor,cursor+jobs.length)
      assert.equal(rows.length,jobs.length)
      rows.forEach((r,i)=>assert(r.arm===arm&&r.block===block&&r.index===jobs[i].index&&r.limit===jobs[i].limit&&r.manifest===sha256))
      cursor+=rows.length
    }else{
      const stock=arm==='mlx'
      const [cmd,...args]=stock?['.cache/bench001/lm/bin/python','research/v0.01/mlx_worker.py',model]:[d+'worker']
      const memory=single?await waitForMemory():undefined
      const power=+execFileSync('pmset',['-g'],{encoding:'utf8'}).match(/lowpowermode\s+(\d)/)[1]
      const begin=Date.now(),r=spawnSync(cmd,args,{input,env:stock?env:{...env,LAB_MLX:model},encoding:'utf8'}),end=Date.now()
      if(single)memory.after=pressure()
      assert.equal(r.status,0,r.stderr)
      const results=r.stdout.trim().split('\n').map(JSON.parse)
      assert.equal(results.length,jobs.length+1)
      assert(results.every(t=>!t.error),JSON.stringify(results.map(t=>t.error)))
      rows=results.slice(1).map((t,i)=>{
        const {index,lang,limit}=jobs[i]
        return {manifest:sha256,memory,block,arm,pid:r.pid,begin,end,power,index,lang,limit,ids:hash(JSON.stringify(t.ids)),
          input:t.ids.length,ms:t.ms,first:t.ttft_ms,gpu:t.gpu_ms,tokens:t.tokens,text:hash(t.text),mtp:t.mtp}
      })
      appendFileSync(file,rows.map(t=>JSON.stringify(t)).join('\n')+'\n')
      console.log(block,arm,r.stderr.trim().slice(-76),rows.map(t=>[t.limit,t.tokens.length,+(1000*(t.tokens.length-1)/(t.ms-t.first)).toFixed(1),t.mtp?.stop_after]))
    }
    pairs.push(rows)
  }
  for(const [i,t] of pairs[0].entries()){
    const other=pairs[1][i]
    assert.equal(other.ids,t.ids)
    if(Math.min(t.tokens.length,other.tokens.length)>=128)bins.find(x=>x.cap===t.limit).n++
  }
  console.log('Completed',bins.map(x=>x.n))
  if(process.argv.includes('--extend')&&bins.every(x=>x.n===10))goal=12
}
assert.equal(cursor,prior.length)
