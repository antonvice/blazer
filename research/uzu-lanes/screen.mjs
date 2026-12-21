// Fixed synthetic inputs plus previously used calibration chats. One resident worker.
import {child,ask} from '../../experiments/trellis_worker.mjs'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const variants=JSON.parse(process.argv[2]||'{"base":{}}')
const keys=['sphere','guitar','circuit','facts','ethics','heating',128,256]
try{
  await ask({user:'Why is water wet?',limit:2})
  for(let pass=0;pass<+(process.argv[3]||2);pass++){
    for(let [i,key] of (pass%2?keys.toReversed():keys).entries()){
      let audit
      const body=typeof key==='number'?{prompt:' red'.repeat(key)}:{user:chats[key][0].content}
      const arms=Object.keys(variants)
      for(let j=0;j<arms.length;j++){
        const arm=arms[(j+pass+keys.indexOf(key))%arms.length]
        const r=await ask({...body,...variants[arm],audit:true,limit:+(process.argv[4]||2)})
        const hash=createHash('sha256').update(JSON.stringify([r.ids,r.audit,r.tokens])).digest('hex')
        assert.equal(hash,audit??=hash,arm+' '+key)
        console.log(JSON.stringify({arm,key,pass,j,n:r.prompt_tokens,tokens:r.tokens,hash,ms:r.ms,gpu:r.gpu_ms,ttft:r.ttft_ms}))
      }
    }
  }
}finally{child.stdin.end()}
