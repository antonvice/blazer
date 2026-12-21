// Use the 18 chats held out of the previous affine trial. Run all six orders.
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {spawnSync,execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'),rows=f=>read(f).trim().split('\n').map(JSON.parse)
const hash=s=>createHash('sha256').update(s).digest('hex')
const b='.cache/bench001/', d='.cache/affine-decode/', source='research/uzu-early/'
const {list,sha256}=JSON.parse(read(source+'sources.json'))
const raw=read('.cache/uzu/early/'+sha256+'.json')
assert.equal(hash(raw),sha256)
const prompts=JSON.parse(raw),prior=rows(source+'chats.jsonl')
const used=new Set(rows('research/affine-tile/chats.jsonl').map(t=>t.index))
const chats=list.filter(t=>!used.has(t.index))
const checks=JSON.parse(read('research/v0.01/checks.json'))
const prompt=t=>'<|im_start|>user\n'+t+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
const env={...Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_'))),
  HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'}
const file=process.argv[2]??d+'chats.jsonl',model=b+'mlx4'
assert.equal(chats.length,18)
assert(!existsSync(file))
for(const [block,order] of ['012','120','201','210','102','021'].entries()){
  const jobs=[{prompt:prompt('Why is the sky blue?'),limit:8},
    ...chats.slice(3*block,3*block+3).map(({index,lang})=>({index,lang,prompt:prompt(prompts[index]),limit:48})),
    ...checks.slice(2*block,2*block+2).map(([q],i)=>({test:2*block+i,prompt:prompt(q),limit:16}))]
  for(const id of order){
    const arm=['old','new','mlx'][id]
    const [cmd,...args]=arm==='mlx'?[b+'lm/bin/python','research/v0.01/mlx_worker.py',model]:
      [arm==='old'?'.cache/affine-tile/worker':d+'worker']
    const settings=arm==='mlx'?{}:{LAB_MLX:model,...arm==='new'&&{LAB_AFFINE_FAST:'1',LAB_AFFINE_OVERLAP:'1'}}
    const input=jobs.map(({prompt,limit})=>JSON.stringify({prompt,limit})).join('\n')+'\n'
    const power=+execFileSync('pmset',['-g'],{encoding:'utf8'}).match(/lowpowermode\s+(\d)/)[1]
    const begin=Date.now(),r=spawnSync(cmd,args,{input,env:{...env,...settings},encoding:'utf8'}),end=Date.now()
    assert.equal(r.status,0,r.stderr)
    const results=r.stdout.trim().split('\n').map(JSON.parse)
    assert.equal(results.length,jobs.length)
    for(const [i,t] of results.entries()){
      assert(!t.error,t.error)
      if(!i)continue
      const {index,lang,test}=jobs[i],ids=hash(JSON.stringify(t.ids))
      if(index!==undefined)assert.equal(ids,prior.find(x=>x.arm==='prior'&&x.index===index).ids)
      appendFileSync(file,JSON.stringify({block,arm,pid:r.pid,begin,end,power,index,lang,test,ids,input:t.ids.length,ms:t.ms,
        first:t.ttft_ms,gpu:t.gpu_ms,tokens:t.tokens,text:hash(t.text),
        correct:test===undefined?undefined:t.text.trim()===checks[test][1]})+'\n')
    }
    console.log(block,arm,results.slice(1,4).map(t=>[(1000*(t.tokens.length-1)/(t.ms-t.ttft_ms)).toFixed(1),t.tokens.length]))
  }
}
