// Toggle the API on adjacent requests in one process. All buffers stay resident.
import {child,ask} from '../../experiments/trellis_worker.mjs'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const samples=['sphere','guitar','circuit','facts','ethics','heating']
try{
  for(const use4 of [false,true])await ask({user:'Hello',use4,limit:8})
  for(let pass=0;pass<4;pass++)for(const [i,key] of samples.entries()){
    let prev
    for(const use4 of ((i+pass)%2?[false,true]:[true,false])){
      const r=await ask({user:chats[key][0].content,limit:8,use4})
      assert.deepEqual(r.tokens,prev??=r.tokens)
      console.log(JSON.stringify({key,pass,arm:use4?'metal4':'serial',n:r.prompt_tokens,tokens:r.tokens,ms:r.ms,ttft:r.ttft_ms,gpu:r.gpu_ms}))
    }
  }
}finally{child.stdin.end()}
