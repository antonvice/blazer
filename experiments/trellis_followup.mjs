// Grow real two-turn prompts by one generated partial reply and a fixed follow-up.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {child,ask} from './trellis_worker.mjs'
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const follow={
  snake:'Show me a very small working example.',
  vector:'What mistake should I avoid here?',
  eulogy:'Could you make that a little gentler?',
  chaos:'Приведи простой пример.',
  chemistry:'Donne-moi un exemple concret.',
  travel:'¿Y en tren cuánto tardaría?'
}
const assistant='<|im_start|>assistant\n<think>\n\n</think>\n\n'
const encode=({role,content})=>'<|im_start|>'+role+'\n'+content+'<|im_end|>\n'
const sha=bytes=>createHash('sha256').update(bytes).digest('hex')
const metrics=r=>({n:r.prompt_tokens,cached:r.cached_tokens,ttft:r.ttft_ms,ms:r.ms,gpu:r.gpu_ms,tokens:r.tokens,ids:sha(JSON.stringify(r.ids))})
try{
  await ask({user:'Hello',limit:4})
  for(const pass of [0,1]){
    const list=Object.entries(follow)
    for(const [i,[key,user]] of (pass?list.reverse():list).entries()){
      const prompt=chats[key].map(encode).join('')+assistant
      const session=key+pass
      const first=await ask({prompt,session,limit:8})
      const req={prompt:prompt+first.text+'<|im_end|>\n'+encode({role:'user',content:user})+assistant,limit:8}
      const rows={key,pass,first:metrics(first),order:i%2?['warm','cold']:['cold','warm']}
      for(const arm of rows.order)rows[arm]=metrics(await ask({...req,session:arm==='warm'?session:''}))
      assert.equal(rows.cold.ids,rows.warm.ids)
      assert.deepEqual(rows.cold.tokens,rows.warm.tokens)
      console.log(JSON.stringify(rows))
    }
  }
}finally{child.stdin.end()}
