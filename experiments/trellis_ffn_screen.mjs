// Interleave variants within a warm process on known chats, with the order reversed on alternate passes.
import {ask,child} from './trellis_worker.mjs'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'

assert(process.env.LAB_FFN,'set LAB_FFN=0 to enable the per-request kernel selector')
const modes=process.argv[2].split(',').map(Number),rounds=Number(process.argv[3]||2)
const limit=Number(process.argv[4]||8),lengths=process.argv[5]?.split(',').map(Number)
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const inputs=lengths?.map(n=>({prompt:' foo'.repeat(n)}))??
  ['sphere','facts','circuit','travel','ethics','guitar'].map(task=>({user:chats[task][0].content.trim()}))
const known=new Map(),mode=process.env.LAB_ROW_REUSE?'reuse':'plan'
try{
  for(const plan of modes)await ask({[mode]:plan,user:'Why is the sky blue?',limit:2})
  for(let round=0;round<rounds;round++)for(const [i,q] of inputs.entries()){
    const start=(i+Math.floor(round/2))%modes.length
    const order=modes.slice(start).concat(modes.slice(0,start))
    for(const plan of round%2?order.reverse():order){
      const {ms,ttft_ms,gpu_ms,tokens,prompt_tokens}=await ask({...q,limit,[mode]:plan,batch:64})
      if(lengths)assert.equal(prompt_tokens,lengths[i])
      if(!known.has(i))known.set(i,tokens)
      assert.deepEqual(tokens,known.get(i))
      console.log(JSON.stringify({round,i,plan,prompt_tokens,ms,ttft_ms,gpu_ms,tokens}))
    }
  }
}finally{child.stdin.end()}
