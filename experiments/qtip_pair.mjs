// Compare integer reconstruction and indexed lookup with identical activations.
import {ask,child} from './trellis_worker.mjs'
import assert from 'node:assert/strict'
const prompts=['Why is the sky blue? Explain like I am five.','How should I organize a messy desk?','What are three good uses for leftover rice?']
const modes=[2,5,6]
try{
  await assert.rejects(ask({user:'x',limit:512}),/invalid/)
  await assert.rejects(ask({user:' hi'.repeat(511),limit:10}),/512/)
  for(const rows of modes){
    const r=await ask({user:'What is the capital of France? Answer in one sentence.',rows,limit:10})
    assert.equal(r.text,'The capital of France is Paris.')
  }
  for(const round of [1,2])for(const [j,user] of prompts.entries()){
    const order=modes.slice(j).concat(modes.slice(0,j))
    for(const rows of round===1?order:order.reverse()){
      const {ms,ttft_ms,gpu_ms,tokens}=await ask({user,rows,limit:10})
      assert.equal(tokens.length,10)
      console.log(JSON.stringify({j,round,rows,ms,ttft_ms,gpu_ms,tokens,tps:9000/(ms-ttft_ms)}))
    }
  }
}finally{child.stdin.end()}
