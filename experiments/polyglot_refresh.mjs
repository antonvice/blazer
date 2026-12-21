// Cross-script transition not represented by the main benchmark, one request
// followed by a repeat of a previous language to check the reset.
import assert from 'node:assert/strict'
import fs from 'node:fs'
const [port,file]=process.argv.slice(2)
const questions=[
 'Write an essay of 400 words in simplified Chinese about the sounds of a city in the early morning. Begin directly with the story. Use Chinese characters throughout.',
 'Please start immediately in Russian and describe a snowy railway station in a story of five paragraphs. Use only Cyrillic words throughout.',
 'Write five paragraphs in Hindi, using only Devanagari, describing a yearly kite festival to a small child. Begin directly with a description.',
 'Write a long poem entirely in Korean about the changing seasons, starting with a winter scene. Use only Hangul.'
]
const post=async q=>{
  const r=await fetch('http://127.0.0.1:'+port+'/v1/chat/completions',{method:'POST',
    headers:{'Content-Type':'application/json'},body:JSON.stringify({model:'qwen4b',messages:[{role:'user',content:q}],
      chat_template_kwargs:{enable_thinking:false},temperature:0,max_tokens:32,cache_prompt:false})})
  assert(r.ok)
  const data=await r.json()
  assert.equal(data.usage.completion_tokens,32)
  assert.equal(data.timings.cache_n,0)
  return data.choices[0].message.content
}
const replies=[]
for(const q of [...questions,questions[0]])replies.push(await post(q))
assert.equal(replies[0],replies.at(-1))
fs.writeFileSync(file,JSON.stringify({questions,replies},null,2)+'\n')
