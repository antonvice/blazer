// Balanced worker order, one model resident at a time. Reuse the ten affine chats
// and two longer boundary cases from the same public corpus.
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {spawnSync,execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'),hash=s=>createHash('sha256').update(s).digest('hex')
const root='research/uzu-early/',b='.cache/bench001/',d='.cache/affine-tile/'
const {list,sha256}=JSON.parse(read(root+'sources.json'))
const raw=read('.cache/uzu/early/'+sha256+'.json')
assert.equal(hash(raw),sha256)
const prompts=JSON.parse(raw), prior=read(root+'chats.jsonl').trim().split('\n').map(JSON.parse)
const chats=list.filter(t=>t.cap===128||[299,624].includes(t.index)).map(t=>t.index)
const checks=JSON.parse(read('research/v0.01/checks.json'))
assert.equal(chats.length,12)
const prompt=t=>'<|im_start|>user\n'+t+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
const env={...Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_'))),
  HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'}
const file=process.argv[2]??d+'chats.jsonl'
assert(!existsSync(file))
for(const bits of [4,2])for(let block=0;block<3;block++){
  const jobs=[{prompt:prompt('Why is the sky blue?'),limit:8},
    ...chats.slice(4*block,4*block+4).map(index=>({index,prompt:prompt(prompts[index]),limit:32})),
    ...checks.slice(4*block,4*block+4).map(([q],i)=>({test:4*block+i,prompt:prompt(q),limit:16}))]
  for(let j=0;j<3;j++){
    const arm=['gemv','tiled','mlx'][(j+block)%3], model=b+'mlx'+bits
    const [cmd,...args]=arm==='mlx'?[b+'lm/bin/python','research/v0.01/mlx_worker.py',model]:[d+'worker']
    const settings=arm==='mlx'?{}:{LAB_MLX:model,...(arm==='gemv'?{LAB_AFFINE_GEMV:'1'}:{})}
    const input=jobs.map(({prompt,limit})=>JSON.stringify({prompt,limit})).join('\n')+'\n'
    const power=+execFileSync('pmset',['-g'],{encoding:'utf8'}).match(/lowpowermode\s+(\d)/)[1]
    const begin=Date.now(),r=spawnSync(cmd,args,{input,env:{...env,...settings},encoding:'utf8'}),end=Date.now()
    assert.equal(r.status,0,r.stderr)
    const rows=r.stdout.trim().split('\n').map(JSON.parse)
    assert.equal(rows.length,jobs.length)
    for(const [i,t] of rows.entries()){
      assert(!t.error,t.error)
      if(!i)continue
      const {index,test}=jobs[i],ids=hash(JSON.stringify(t.ids))
      if(index!==undefined)assert.equal(ids,prior.find(x=>x.arm==='prior'&&x.index===index).ids)
      const row={bits,block,arm,pid:r.pid,begin,end,power,index,test,ids,input:t.ids.length,ms:t.ms,
        first:t.ttft_ms,gpu:t.gpu_ms,tokens:t.tokens,text:hash(t.text),
        correct:test===undefined?undefined:t.text.trim()===checks[test][1]}
      appendFileSync(file,JSON.stringify(row)+'\n')
    }
    console.log(bits,block,arm,rows.slice(1,5).map(t=>Math.round(t.ttft_ms)))
  }
}
