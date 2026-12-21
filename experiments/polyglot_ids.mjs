// Reconstruct the exact UTF-8 stream with MAX's checkpoint vocabulary.
// The GPT byte alphabet maps otherwise unprintable bytes above U+00FF.
import {readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const json=f=>JSON.parse(readFileSync(f))
const {model,added_tokens}=json('.cache/models/max-Qwen3.5-4B/tokenizer.json')
const alphabet=new Map()
let extra=256
for(let b=0;b<256;b++){
  const printable=(b>=33&&b<=126)||(b>=161&&b<=172)||b>=174
  alphabet.set(String.fromCodePoint(printable?b:extra++),b)
}
const bytes=new Map(Object.entries(model.vocab).map(([piece,id])=>[id,Buffer.from([...piece].map(k=>{
  assert(alphabet.has(k))
  return alphabet.get(k)
}))]))
for(const {id,content} of added_tokens)bytes.set(id,Buffer.from(content))
const inputs=json(process.argv[2])
for(const [k,{tokens,prompt}] of Object.entries(inputs)){
  assert(Buffer.concat(tokens.map(id=>bytes.get(id))).equals(Buffer.from(prompt)),k+' did not round trip')
}
console.log(Object.keys(inputs).length,'inputs decode byte-for-byte under MAX vocabulary')
