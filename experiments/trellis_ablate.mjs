// No holdout data. Rotate the first arm, then reverse each order.
import {ask,child} from './trellis_worker.mjs'
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
const prompts=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const packed=process.argv[2]==='packed'
const confirm=process.argv[2]==='confirm'
const choices=confirm?[{sme:false,rows:14},{sme:true,rows:14},{sme:true,cpu_rows:4608,rows:14}]:packed?[2,11,12,13,14].map(rows=>({rows})):
  [{sme:false},{sme:true},...[1152,2304,4608].map(cpu_rows=>({sme:true,cpu_rows}))]
const tasks=packed?['sphere','guitar','facts']:['sphere','guitar','facts','heating']
const baseline=new Map()
try{
  for(const c of choices)await ask({user:'Describe a wild bird.',limit:2,batch:32,...c})
  for(const round of [1,2])for(const [i,task] of tasks.entries()){
    const order=choices.slice(i).concat(choices.slice(0,i))
    for(const opt of round===1?order:order.reverse()){
      const limit=confirm?24:packed?8:4
      const r=await ask({user:prompts[task][0].content.trim(),limit,batch:32,...opt})
      const {tokens,ms,ttft_ms,gpu_ms,sme_ms,sme_tiles,prompt_tokens}=r
      if(!baseline.has(task))baseline.set(task,tokens)
      assert.deepEqual(tokens,baseline.get(task))
      assert.equal(tokens.length,limit)
      if(opt.sme)assert(sme_tiles>0)
      console.log(JSON.stringify({task,round,...opt,tokens,prompt_tokens,ms,ttft_ms,gpu_ms,
        decode_ms:(ms-ttft_ms)/(limit-1),sme_ms,sme_tiles}))
    }
  }
}finally{child.stdin.end()}
