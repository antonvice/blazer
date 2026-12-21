// Fresh OASST1 threads held back from all earlier timing and kernel choices.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import fs from 'node:fs'
const messages=[]
for(let n=1300;n<=1700;n+=100)
  messages.push(...JSON.parse(fs.readFileSync('.cache/solo/'+n+'.json')).rows)
const ids={"language":1497,"variance":1461,"monologue":1471,"friend":1403,"bears":1522,"quantum":1511,"cooking":1729,"trails":1719}
const used=new Set(Object.values(JSON.parse(fs.readFileSync('results/solo/sources.json')).sources).flat().map(r=>r.message))
const prompts={},sources={}
for(const [name,index] of Object.entries(ids)){
  let {row}=messages.find(m=>m.row_idx===index)
  const chain=[]
  while(row){
    assert(row.review_result && !row.deleted && !row.synthetic && row.lang==='en' && !used.has(row.message_id))
    used.add(row.message_id)
    chain.unshift(row)
    row=row.parent_id?messages.find(m=>m.row.message_id===row.parent_id).row:null
  }
  assert.deepEqual(chain.map(r=>r.role),Object.keys(prompts).length%2?['prompter','assistant','prompter']:['prompter'])
  sources[name]=chain.map(r=>r.message_id)
  prompts[name]=chain.map(r=>({role:r.role==='prompter'?'user':'assistant',content:r.text}))
}
const data=JSON.stringify(prompts,null,2)+'\n'
const archive='results/step/fresh-sources.json'
const provenance={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:'validation',
  sha256:createHash('sha256').update(data).digest('hex'),ids,sources}
if(fs.existsSync(archive))assert.deepEqual(JSON.parse(fs.readFileSync(archive)),provenance)
else fs.writeFileSync(archive,JSON.stringify(provenance,null,2)+'\n')
fs.mkdirSync('.cache/step',{recursive:true})
fs.writeFileSync('.cache/step/fresh.json',data)
