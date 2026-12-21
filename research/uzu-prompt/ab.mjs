// Use one resident process for interleaved scheduling comparisons. No prefix hits.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {child,ask} from '../../experiments/trellis_worker.mjs'
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const arms={chunk:{batch:64,parts:1,test:''},layer:{parts:1,test:'s'},u32:{parts:1}}
const samples=['sphere','guitar','circuit','facts','ethics','heating',16,32,65,72,96,128,160,256]
try{
  await ask({user:'Hello',limit:3})
  for(let pass=0;pass<2;pass++)for(const [i,key] of samples.entries()){
    const body=typeof key==='string'?{user:chats[key][0].content}:{prompt:' red'.repeat(key)}
    let ref
    for(let j=0;j<3;j++){
      const arm=Object.keys(arms)[(i+pass+j)%3]
      const r=await ask({...body,...arms[arm],limit:4})
      assert.deepEqual(r.tokens,ref??=r.tokens)
      console.log(JSON.stringify({key,pass,j,arm,n:r.prompt_tokens,tokens:r.tokens,ms:r.ms,gpu:r.gpu_ms,ttft:r.ttft_ms}))
    }
  }
}finally{child.stdin.end()}
