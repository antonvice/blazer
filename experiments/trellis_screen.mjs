// Alternate whole processes, one resident at a time. Compare the same token IDs.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {ask,child} from './trellis_worker.mjs'
const [arm,pass]=process.argv.slice(2)
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const items=['sphere','guitar','circuit','facts','ethics','heating',72,96,128,160]
try {
  await ask({user:'Why is the sky blue?',limit:5})
  for(const key of (+pass%2?[...items].reverse():items)){
    const body=typeof key==='string'?{user:chats[key][0].content}:{prompt:' red'.repeat(key)}
    const r=await ask({...body,limit:8})
    console.log(JSON.stringify({arm,pass:+pass,key,n:r.prompt_tokens,ms:r.ms,ttft:r.ttft_ms,gpu:r.gpu_ms,
      tokens:r.tokens,hash:createHash('sha256').update(JSON.stringify(r.ids)).digest('hex')}))
  }
}finally{child.stdin.end()}
