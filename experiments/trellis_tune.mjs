// Tune prompt and decode separately on three tasks outside the six-chat comparison.
import {ask,child} from './trellis_worker.mjs'
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {median} from './step_stats.mjs'
const dir=process.argv[2]
const cases=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const inputs=['chemistry','snake','heating'].map(task=>cases[task][0].content.trim())
const prompt=[{batch:16,parts:0},{batch:16,parts:4},{batch:16,parts:16},{batch:32,parts:4},{batch:32,parts:8}]
const decode=[2,6,7,8].map(rows=>({rows}))
const rank=(data,opts)=>opts.map((o,j)=>({...o,ms:median(data.filter(r=>r.j===j).map(r=>r.score))})).sort((a,b)=>a.ms-b.ms)
async function trial(phase,opts){
  const data=[],limit=phase==='prompt'?2:7
  for(const opt of opts)await ask({user:'Count to ten in words.',...opt,limit:2})
  for(const round of [1,2])for(const [i,user] of inputs.entries()){
    const keys=opts.map((_,j)=>(i+j)%opts.length)
    for(const j of round===1?keys:keys.reverse()){
      const {ms,ttft_ms,gpu_ms,tokens,prompt_tokens}=await ask({user,...opts[j],limit})
      assert.equal(tokens.length,limit)
      const score=phase==='prompt'?ttft_ms:(ms-ttft_ms)/(limit-1)
      const rec={phase,round,i,j,...opts[j],tokens,prompt_tokens,ms,ttft_ms,gpu_ms,score}
      data.push(rec)
    }
  }
  for(const r of data)r.equal=JSON.stringify(r.tokens)===JSON.stringify(data.find(b=>b.i===r.i&&b.j===0).tokens)
  for(const r of data)console.log(JSON.stringify(r))
  return rank(data,opts).map(o=>({...o,equal:data.every(r=>!Object.keys(opts[0]).every(k=>r[k]===o[k])||r.equal)}))
}
try{
  const p=await trial('prompt',prompt),d=await trial('decode',decode)
  const {parts,batch}=p.find(r=>r.equal),{rows}=d.find(r=>r.equal)
  writeFileSync(dir+'/choice.json',JSON.stringify({parts,batch,rows,p,d},null,2)+'\n')
}finally{child.stdin.end()}
