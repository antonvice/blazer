// Only the warm, complete requests count. spawnSync waits for full process exit.
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {spawnSync,execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'), hash=s=>createHash('sha256').update(s).digest('hex')
const b='.cache/bench001/',d='.cache/affine-mtp/',a='research/affine-mtp/',model=b+'mlx4'
const {list,sha256}=JSON.parse(read(a+'sources.json'))
const data=read(d+'prompts.json'),prompts=JSON.parse(data)
assert.equal(hash(data),sha256)
assert.equal(list.length,30)
const wrap=t=>'<|im_start|>user\n'+t+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
const env={...Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_'))),
  HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'}
const file=process.argv[2]??d+'chats.jsonl'
assert(!existsSync(file))
const checks=JSON.parse(read('research/v0.01/checks.json'))
for(const [block,order] of ['012','120','201','210','102','021'].entries()){
  const jobs=[{prompt:wrap('Why is the sky blue?'),limit:12},
    ...list.slice(5*block,5*block+5).map(({index,lang})=>({index,lang,prompt:wrap(prompts[index]),limit:48})),
    ...checks.slice(2*block,2*block+2).map(([q],i)=>({test:2*block+i,prompt:wrap(q),limit:16}))]
  for(const id of order){
    const arm=['base','mtp','mlx'][id]
    const [cmd,...args]=arm==='mlx'?[b+'lm/bin/python','research/v0.01/mlx_worker.py',model]:
      [arm==='base'?'.cache/affine-tile/worker':d+'worker']
    const input=jobs.map(({prompt,limit})=>JSON.stringify({prompt,limit})).join('\n')+'\n'
    const power=+execFileSync('pmset',['-g'],{encoding:'utf8'}).match(/lowpowermode\s+(\d)/)[1]
    const begin=Date.now(),r=spawnSync(cmd,args,{input,env:arm==='mlx'?env:{...env,LAB_MLX:model},encoding:'utf8'}),end=Date.now()
    assert.equal(r.status,0,r.stderr)
    const results=r.stdout.trim().split('\n').map(JSON.parse)
    assert.equal(results.length,jobs.length)
    for(const [i,t] of results.entries()){
      assert(!t.error,t.error)
      if(!i)continue
      const {index,lang,test}=jobs[i],ids=hash(JSON.stringify(t.ids))
      appendFileSync(file,JSON.stringify({block,arm,pid:r.pid,begin,end,power,index,lang,test,ids,input:t.ids.length,ms:t.ms,
        first:t.ttft_ms,gpu:t.gpu_ms,tokens:t.tokens,text:hash(t.text),mtp:t.mtp,
        correct:test===undefined?undefined:t.text.trim()===checks[test][1]})+'\n')
    }
    console.log(block,arm,r.stderr.trim().slice(-82),results.slice(1,6).map(t=>[(1000*(t.tokens.length-1)/(t.ms-t.ttft_ms)).toFixed(1),t.tokens.length]))
  }
}
