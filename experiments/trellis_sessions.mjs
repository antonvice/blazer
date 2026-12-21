// Compare cold and cached complete prompts. These fingerprints include KV, convolution,
// FP32 recurrent state and final logits. Timings with audit enabled are diagnostic.
import assert from 'node:assert/strict'
import {ask,child} from './trellis_worker.mjs'
const pad=n=>' green'.repeat(n)
const compare=async(session,prompt,expected)=>{
  const req={prompt,limit:3,audit:true}
  const warm=await ask({...req,session}),cold=await ask({...req,batch:64,parts:1})
  assert.equal(warm.cached_tokens,expected)
  assert.deepEqual(warm.ids,cold.ids)
  assert.equal(warm.audit.length,57)
  assert.deepEqual(warm.audit,cold.audit)
  assert.deepEqual(warm.tokens,cold.tokens)
  console.log(JSON.stringify({session,n:warm.prompt_tokens,cached:expected,tokens:warm.tokens,matched:warm.audit.length}))
}
try{
  await compare("a",pad(17),0)
  await compare("b",pad(35),0)
  await compare("a",pad(18),17)
  await compare("b",pad(35),35)
  await compare("a",pad(33),0)
  await compare("b",pad(64),35)
  await compare("a",pad(65),0)
  await compare("b",pad(66),0)
  await compare("a",pad(96),65)
  await compare("a",pad(97),0)
  await compare("a"," blue"+pad(99),0)
  await compare("a",pad(261),0)
  await compare("a",pad(319),261)
  await assert.rejects(ask({prompt:pad(1023),limit:2,session:'a'}),/over 1024/)
  await assert.rejects(ask({prompt:pad(5),session:'x'.repeat(129)}),/too long/)
  await compare("a",pad(320),319)
  await compare("c",pad(1),0)
  await compare("b",pad(66),0)
  await compare("c",pad(2),0)
  await compare("c",pad(16),2)
  // Cross both ways, interleave a second history and retire the alternate
  // after the last switch. A real edit must invalidate both snapshots.
  await compare("d",pad(71),0)
  await compare("d",pad(101),0)
  await compare("e",pad(187),0)
  await compare("e",pad(215),0)
  await compare("d",pad(135),71)
  await compare("e",pad(246),187)
  await compare("d",pad(164),101)
  await compare("e",pad(257),215)
  await compare("e",pad(258),257)
  await compare("d"," blue"+pad(196),0)
  await compare("d",pad(201),0)
}finally{child.stdin.end()}
