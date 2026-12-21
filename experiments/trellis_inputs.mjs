import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8')
const sha=x=>createHash('sha256').update(x).digest('hex')
const all=Array.from({length:22},(_,i)=>JSON.parse(read('.cache/solo/'+i*100+'.json')).rows).flat()
const final=process.argv.includes('final')
const dir=final?'research/uzu-long/final':'research/uzu-long'
const cache='.cache/uzu/long'
const used=['solo/sources','fuse/sources','step/fresh-sources',...(final?['uzu-long/sources']:[])].map(f=>read('research/'+f+'.json')).join('')
const approved=r=>r.review_result&&!r.deleted&&!r.synthetic&&!used.includes(r.message_id)

// Fixed before scoring. Do not choose prompts by engine output or runtime.
const groups=final?[
 [128,[1766,576,129,121,1634,1131,493,1741,289,198]],
 [256,[1944,269,1607,1651,281,1547,861,125,1296,1902]],
 [512,[1753,955,105,1677,439,922,2135,137,696,101]]
]:[
 [128,[1595,2184,1818,533,1121,554,1705,194,370,2115]],
 [256,[585,2041,1057,814,987,362,391,1212,338,2103]],
 [512,[1143,753,2155,16,358,1780,778,4,145,431]]
]
const order=Array.from({length:10},(_,i)=>groups.map(([cap,ids],j)=>[cap,ids[i],(i+j)%2?'lab':'uzu'])).flat()
const spare=final?[1848,471,113,647,1075,1485,451,261]:[602,721,643,741,1053,395,179,20]
const chats={},seen=new Set()
const list=[...order,...spare.map((id,i)=>[128,id,i%2?'lab':'uzu'])].map(([cap,index,first],i)=>{
  const r=all.find(x=>x.row_idx===index).row
  assert(approved(r)&&!r.parent_id&&r.role==='prompter')
  const text=r.text.trim(),hash=sha(text)
  assert(Buffer.byteLength(text)<450&&!seen.has(hash)&&!text.includes('<|'))
  seen.add(hash)
  chats[index]=text
  return {index,cap,first,spare:i>=30,lang:r.lang,id:r.message_id,hash}
})
const data=JSON.stringify(chats)
const manifest={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:'validation',sha256:sha(data),list}
if(process.argv[2]==='freeze')writeFileSync(dir+'/sources.json',JSON.stringify(manifest,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(manifest,JSON.parse(read(dir+'/sources.json')))
writeFileSync(cache+'/'+manifest.sha256+'.json',data)
