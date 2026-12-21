// Public OASST1 validation subset. Keep message text local, publish IDs + hash.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import fs from 'node:fs'
const rows=new Map()
for(let n=0;n<=1300;n+=100){
  const page=JSON.parse(fs.readFileSync('.cache/solo/'+n+'.json'))
  for(const {row_idx:id,row:r} of page.rows)rows.set(r.message_id,{...r,id})
}
function chain(r){
 if(!r || r.deleted||r.synthetic||!r.review_result||r.lang!=='en'||!r.text)return []
 if(!r.parent_id)return [r]
 const prev=chain(rows.get(r.parent_id))
 return prev.length?[...prev,r]:[]
}
const picks={
  "forecast": 41,
  "pc": 86,
  "france": 231,
  "libraries": 313,
  "romeo": 326,
  "advice": 673,
  "pygame": 467,
  "diffusion": 888,
  "planets": 509,
  "steel": 998,
  "film": 770,
  "memoir": 1028,
  "cat": 786,
  "oceans": 1311,
  "calculus": 65,
  "culture": 1335
}
const chats={}, sources={}, roots=new Set()
for(const [name,id] of Object.entries(picks)){
  const thread=chain([...rows.values()].find(r=>r.id===id))
  assert.deepEqual(thread.map(r=>r.role),Object.keys(chats).length%2?['prompter','assistant','prompter']:['prompter'])
  assert(!roots.has(thread[0].id))
  roots.add(thread[0].id)
  sources[name]=thread.map(r=>({index:r.id,message:r.message_id}))
  chats[name]=thread.map(r=>({role:r.role==='prompter'?'user':'assistant',content:r.text}))
}
const data=JSON.stringify(chats,null,2)+'\n'
const provenance={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:'validation',license:'Apache-2.0',
  sha256:createHash('sha256').update(data).digest('hex'),sources}
const path='results/solo/sources.json'
if(fs.existsSync(path))assert.deepEqual(JSON.parse(fs.readFileSync(path)),provenance)
else fs.writeFileSync(path,JSON.stringify(provenance,null,2)+'\n')
fs.writeFileSync('.cache/solo/chats.json',data)
