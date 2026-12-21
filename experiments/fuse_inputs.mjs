import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const read=f=>JSON.parse(fs.readFileSync(f))
const rows=[1800,1900,2000].flatMap(n=>read('.cache/solo/'+n+'.json').rows)
const used=new Set([...Object.values(read('research/solo/sources.json').sources).flat().map(r=>r.message),
  ...Object.values(read('research/step/fresh-sources.json').sources).flat()])
const picks={guitar:1806,snake:1830,ethics:1890,vector:1908,sphere:1956,eulogy:1866,
  heating:2002,chaos:1880,circuit:1860,chemistry:1838,facts:2015,travel:2080}
const sources={},chats={}
for(const [task,index] of Object.entries(picks)){
  let {row}=rows.find(r=>r.row_idx===index)
  const chain=[]
  while(row){
    assert(row.review_result&&!row.deleted&&!row.synthetic&&!used.has(row.message_id))
    used.add(row.message_id)
    chain.unshift(row)
    row=row.parent_id?rows.find(r=>r.row.message_id===row.parent_id).row:null
  }
  assert.deepEqual(chain.map(r=>r.role),Object.keys(chats).length%2?['prompter','assistant','prompter']:['prompter'])
  sources[task]={index,lang:chain[0].lang,ids:chain.map(r=>r.message_id)}
  chats[task]=chain.map(r=>({role:r.role==='prompter'?'user':'assistant',content:r.text}))
}
const data=JSON.stringify(chats,null,2)+'\n'
const provenance={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:'validation',
  sha256:createHash('sha256').update(data).digest('hex'),sources}
const archive='research/fuse/sources.json'
if(fs.existsSync(archive))assert.deepEqual(read(archive),provenance)
else fs.writeFileSync(archive,JSON.stringify(provenance,null,2)+'\n')
const dir=process.argv[2]||'.cache/fuse'
fs.mkdirSync(dir,{recursive:true})
fs.writeFileSync(dir+'/chats.json',data)
