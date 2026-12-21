// Calibration on known prompts only. Reverse the order in the second round.
import {ask,child} from './trellis_worker.mjs'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
const data=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const phase=process.argv[2],sme=phase==='sme'
const configs=sme?[{sme:false},{sme:true}]: (phase==='pair'?[2,8,11]:[2,8,9,10]).map(rows=>({rows}))
const tasks=sme?['sphere','guitar','facts','heating']:['sphere','guitar','facts']
const base=new Map()
try{
  for(const opt of configs)await ask({user:'How do sailing boats work?',limit:2,batch:32,...opt})
  for(const round of [1,2])for(const [i,task] of tasks.entries()){
    const order=configs.map((_,j)=>(j+i)%configs.length)
    for(const index of round===1?order:order.reverse()){
      const opt=configs[index],limit=sme?4:8
      const r=await ask({user:data[task][0].content.trim(),limit,batch:32,...opt})
      assert.equal(r.tokens.length,limit)
      if(!base.has(task))base.set(task,r.tokens)
      if(opt.sme)assert(r.sme_tiles>0)
      const {ms,gpu_ms,ttft_ms,prompt_tokens,sme_tiles,sme_ms,tokens}=r
      console.log(JSON.stringify({task,round,...opt,ms,gpu_ms,ttft_ms,prompt_tokens,sme_tiles,sme_ms,tokens,
        equal:JSON.stringify(base.get(task))===JSON.stringify(tokens),decode_ms:(ms-ttft_ms)/(limit-1)}))
    }
  }
}finally{child.stdin.end()}
