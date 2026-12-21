// Fixed input lengths, forward and reverse sweeps. Reject any changed token IDs.
import {ask,child} from './trellis_worker.mjs'
import assert from 'node:assert/strict'
const truth=new Map()
try{
  const choices=[0,2,4,8]
  for(const parts of choices)await ask({user:'Why is the sky blue?',parts,limit:2})
  for(const round of [1,2])for(const [i,length] of [16,24,32,48,64].entries()){
    const order=choices.slice(i).concat(choices.slice(0,i))
    for(const parts of round===1?order:order.reverse()){
      const {ms,ttft_ms,gpu_ms,tokens,prompt_tokens}=await ask({prompt:' foo'.repeat(length),parts,limit:2})
      assert.equal(prompt_tokens,length)
      if(!truth.has(length))truth.set(length,tokens)
      assert.deepEqual(tokens,truth.get(length))
      console.log(JSON.stringify({length,round,parts,ms,ttft_ms,gpu_ms,tokens}))
    }
  }
}finally{child.stdin.end()}
