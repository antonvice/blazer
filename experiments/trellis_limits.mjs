// Exercise real tokenization and the last cache slots through one resident worker.
import assert from 'node:assert/strict'
import {ask,child} from './trellis_worker.mjs'
const prompt=n=>'<|im_start|>'.repeat(n)
try{
  const req={user:'What is the capital of France?',batch:32,limit:4}
  const first=await ask(req)
  const lean=!!process.env.LAB_PACKED_PREFILL,layered=!!process.env.LAB_LAYERED
  if(!lean)assert(first.sme_tiles>0)
  await assert.rejects(ask({prompt:prompt(1023),limit:2}),/over 1024/)
  await assert.rejects(ask({...req,limit:1024}),/invalid/)
  await assert.rejects(ask({...req,limit:0}),/invalid/)
  const chat='<|im_start|>user\n'+req.user+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
  const packed=lean||process.env.LAB_QTIP?{rows:14,sme:false}:{}
  if(lean){
    for(const change of [{rows:2},{parts:16},{parts:3},{batch:layered?1025:65},{sme:true}]){
      await assert.rejects(ask({...req,...change}),/packed prefill|invalid|enable SME/)
    }
    if(process.env.LAB_FFN)for(const plan of [-1,32])await assert.rejects(ask({...req,plan}),/invalid FFN/)
    if(process.env.LAB_ROW_REUSE)for(const reuse of [-1,16])
      await assert.rejects(ask({...req,reuse}),/invalid row reuse/)
    for(const n of [1,16,17,24,25,32,33,48,49,63,64,65]){
      const input=n===1?{prompt:'Write'}:{user:'Repeat'+' foo'.repeat(n-13)}
      const q={...input,limit:3}
      const ref=await ask({...q,batch:32,plan:0,reuse:0}),wide=await ask({...q,batch:layered?1024:64})
      assert.equal(wide.prompt_tokens,n)
      assert.equal(wide.tokens.length,3,'output length at '+n)
      assert.deepEqual(wide.tokens,ref.tokens)
    }
    if(layered)for(const width of [8,31,65])await assert.rejects(ask({...req,width}),/invalid tile/)
  }else if(packed.rows){
    for(const cpu_rows of [-16,1,18432])await assert.rejects(ask({...req,cpu_rows}),/cpu_rows/)
    await assert.rejects(ask({...req,...packed,cpu_rows:16}),/cpu_rows/)
    await assert.rejects(ask({...req,rows:15}),/invalid/)
    for(const n of [16,17,32,33,65]){
      const q={...packed,prompt:prompt(n),batch:32,limit:3}
      const plain=await ask(q),split=await ask({...q,sme:true,cpu_rows:4608})
      assert.equal(plain.prompt_tokens,n)
      assert(split.sme_tiles>0)
      assert.deepEqual(split.tokens,plain.tokens)
    }
  }
  const edge=await ask({...packed,prompt:' foo'.repeat(1022-first.prompt_tokens)+chat,limit:2,batch:layered?1024:lean?64:32})
  assert.equal(edge.prompt_tokens,1022)
  assert.equal(edge.tokens.length,2)
  const last=await ask(req)
  assert.deepEqual(first.tokens,last.tokens)
  console.log(JSON.stringify({prompt:edge.prompt_tokens,generated:edge.tokens.length,
    rejected:['1023+2','limit 1024','limit 0'],freshTokens:last.tokens,packed:!!packed.rows,packedPrefill:lean}))
}finally{child.stdin.end()}
