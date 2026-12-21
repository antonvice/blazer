// Collect AMC memory counters separately from scoring. These include all graphics clients.
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {ask,child} from './trellis_worker.mjs'
const io=spawn('.cache/uzu/next/io',[],{stdio:['pipe','pipe','inherit']})
const lines=createInterface({input:io.stdout})[Symbol.asyncIterator]()
async function sample(){
  io.stdin.write('\n')
  return JSON.parse((await lines.next()).value)
}
const user=JSON.parse(readFileSync('.cache/uzu/chats.json')).heating[0].content.trim()
const {batch,parts}=JSON.parse(readFileSync(process.argv[2]+'/choice.json'))
const tests={idle:null,prior:{batch:16,parts:0},tuned:{batch,parts},decode:{rows:2},hash4:{rows:8}}
try{
  await lines.next()
  for(const rows of [2,8])await ask({user,limit:3,rows})
  for(const round of [1,2,3]){
    const keys=Object.keys(tests)
    for(const name of round===2?keys.reverse():keys){
      let count=0,ms=0,gpu_ms=0
      const req=tests[name]
      await sample()
      if(!req)await new Promise(r=>setTimeout(r,1000))
      else do{
        const r=await ask(req.rows?{user:'Describe a beach in detail.',limit:16,...req}:{user,limit:1,...req})
        assert.equal(r.tokens.length,req.rows?16:1)
        ms+=r.ms;gpu_ms+=r.gpu_ms;count++
      }while(ms<950)
      const raw=await sample()
      assert(raw.ns>8e8&&raw['GFX DCS RD']>0&&raw['GFX DCS WR']>=0)
      console.log(JSON.stringify({name,round,count,ms,gpu_ms,raw,read:raw['GFX DCS RD']/raw.ns,write:raw['GFX DCS WR']/raw.ns}))
    }
  }
}finally{io.stdin.end();child.stdin.end()}
