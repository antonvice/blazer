// Calibration only. Compare the same prefix and cap, alternating the tile order.
import {readFileSync} from 'node:fs'
import {ask,child} from './trellis_worker.mjs'
import assert from 'node:assert/strict'
const tasks=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const mode=process.argv[2],old=mode==='prior',limit=Number(process.argv[3]||4)
try{
  const names=['sphere','guitar','circuit','facts','travel','ethics']
  for(const batch of old?[32]:[32,64])await ask({user:'Why is the sky blue?',rows:14,batch,limit:2})
  for(const round of [1,2])for(const [i,task] of names.entries()){
    let first
    for(const batch of old?[32]:(round+i)%2?[32,64]:[64,32]){
      const r=await ask({user:tasks[task][0].content.trim(),limit,rows:14,batch})
      first??=r.tokens
      assert.deepEqual(r.tokens,first)
      const {prompt_tokens,ms,ttft_ms,gpu_ms,tokens}=r
      console.log(JSON.stringify({mode,round,task,batch,prompt_tokens,ms,ttft_ms,gpu_ms,tokens}))
    }
  }
}finally{child.stdin.end()}
