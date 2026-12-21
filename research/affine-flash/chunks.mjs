// One resident model per arm. Reverse the ordering on the second pass.
import {createHash} from 'node:crypto'
import {spawn,execFileSync} from 'node:child_process'
import {once} from 'node:events'
import {createInterface} from 'node:readline'
import {readFileSync,closeSync,openSync,unlinkSync} from 'node:fs'
import assert from 'node:assert/strict'
const d='.cache/affine-flash/', base='.cache/affine-long/', model='.cache/bench001/mlx4'
const prompt=JSON.parse(readFileSync(base+'2048.json'))
const ids=JSON.parse(readFileSync(base+'sources.json')).prompts[2048].ids
const lock=base+'running'
const pressure=()=>+execFileSync('sysctl',['-n','kern.memorystatus_vm_pressure_level'])
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_')))
env.HF_HUB_OFFLINE=env.TRANSFORMERS_OFFLINE='1'
env.LAB_MLX=model
const warm={prompt:'<|im_start|>user\nExplain caches.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',limit:6,chunk:128}
closeSync(openSync(lock,'wx'))
try{
  for(const [arm,order] of [['mlx',[2048,512,128]],['mojo',[128,512,-128]]]){
    while(pressure()!==1)await new Promise(resolve=>setTimeout(resolve,5000))
    const cmd=arm==='mlx'?['.cache/bench001/lm/bin/python',d+'chunks.py',model]:[d+'chunks']
    const proc=spawn(cmd[0],cmd.slice(1),{env,stdio:['pipe','pipe','inherit']})
    const exit=once(proc,'close')
    const stream=createInterface({input:proc.stdout})[Symbol.asyncIterator]()
    async function call(req){
      proc.stdin.write(JSON.stringify(req)+'\n')
      const r=JSON.parse((await stream.next()).value)
      assert(!r.error,r.error)
      return r
    }
    try{
      await call(warm)
      for(const chunk of [...order,...order.toReversed()]){
        const begin=Date.now(),before=pressure()
        const r=await call({...prompt,chunk})
        const end=Date.now(),after=pressure()
        assert.equal(createHash('sha256').update(JSON.stringify(r.ids)).digest('hex'),ids)
        assert.equal(r.tokens.length,32)
        console.log(JSON.stringify({arm,chunk:Math.abs(chunk),panel:chunk<0,begin,end,before,after,ids,
          first:r.ttft_ms,ms:r.ms,tokens:r.tokens}))
      }
    }finally{
      proc.stdin.end()
      assert.equal((await exit)[0],0)
    }
  }
}finally{unlinkSync(lock)}
