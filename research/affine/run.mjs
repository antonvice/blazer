// Reuse the ten v0.01 chats originally assigned to the 128-token stratum.
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {spawnSync,execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const root='research/affine/',d='.cache/affine/',b='.cache/bench001/'
const read=f=>readFileSync(f,'utf8'),hash=t=>createHash('sha256').update(t).digest('hex')
const src='research/uzu-early/'
const {list,sha256}=JSON.parse(read(src+'sources.json'))
const raw=read('.cache/uzu/early/'+sha256+'.json')
assert.equal(hash(raw),sha256)
const prompts=JSON.parse(raw),prior=read(src+'chats.jsonl').trim().split('\n').map(JSON.parse)
const tasks=list.filter(q=>q.cap===128).map(q=>q.index)
assert.equal(tasks.length,10)
const prompt=t=>'<|im_start|>user\n'+t+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
const env={...Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_'))),
  HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'}
const arms=['mojo2','mlx2','mirai','mojo4','mlx4']
const file=root+'chats.jsonl'
assert(!existsSync(file))
for(let block=0;block<5;block++){
  const order=[0,1,4,2,3].map(i=>arms[(i+block)%5])
  const jobs=[null,...tasks.slice(block*2,block*2+2)]
  for(const arm of order){
    const model=b+'mlx'+arm.at(-1)
    const [cmd,...args]=arm==='mirai'?['.cache/uzu/qwen-s']:
      arm.startsWith('mlx')?[b+'lm/bin/python','research/v0.01/mlx_worker.py',model]:[d+'worker']
    const settings=arm==='mirai'?{LAB_PACKED_PREFILL:'1',LAB_FFN:'7',LAB_ROW_REUSE:'15',LAB_LAYERED:'1'}:
      arm.startsWith('mojo')?{LAB_MLX:model}:{}
    const input=jobs.map(i=>JSON.stringify({prompt:prompt(i===null?'Why is the sky blue?':prompts[i]),limit:i===null?8:64})).join('\n')+'\n'
    const power=+execFileSync('pmset',['-g'],{encoding:'utf8'}).match(/lowpowermode\s+(\d)/)[1]
    const begin=Date.now(),r=spawnSync(cmd,args,{input,env:{...env,...settings},encoding:'utf8'}),end=Date.now()
    assert.equal(r.status,0,r.stderr)
    const rows=r.stdout.trim().split('\n').map(JSON.parse)
    assert.equal(rows.length,3)
    for(const [i,t] of rows.entries()){
      assert(!t.error,t.error)
      const index=jobs[i],n=t.tokens.length,ids=hash(JSON.stringify(t.ids))
      assert(t.ms>=t.ttft_ms&&t.ttft_ms>0)
      if(index===null)continue
      assert.equal(ids,prior.find(x=>x.arm==='prior'&&x.index===index).ids)
      const rate=n>1?1000*(n-1)/(t.ms-t.ttft_ms):null
      const row={arm,block,index,power,pid:r.pid,begin,end,input:t.ids.length,ids,n,ms:t.ms,
        first:t.ttft_ms,rate,gpu:t.gpu_ms,tokens:t.tokens,text:hash(t.text)}
      appendFileSync(file,JSON.stringify(row)+'\n')
      console.log(block,arm,index,n,rate?.toFixed(1),t.ttft_ms.toFixed())
    }
  }
}
