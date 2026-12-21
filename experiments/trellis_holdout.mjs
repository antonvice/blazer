// Fixed, disjoint questions. Each of the six engine orders appears five times.
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'),sha=s=>createHash('sha256').update(s).digest('hex')
const used=['solo/sources','fuse/sources','step/fresh-sources','uzu-long/sources','uzu-long/final/sources']
  .map(f=>read('research/'+f+'.json')).join('')
const sets=[
  [836,1224,277,117,1411,1274,1935,411,1578,790],
  [1972,109,802,251,1241,285,214,1663,37,1014],
  [580,2167,1163,1922,545,403,149,423,407,1561]
]
const reserves=[782,53,497,1663,1005,484,2027,1109].filter(i=>!sets.flat().includes(i))
const prompts={},seen=new Set()
const orders=['lpu','pul','ulp','upl','plu','lup']
const list=[...Array.from({length:30},(_,i)=>sets[i%3][Math.floor(i/3)]),...reserves].map((index,i)=>{
  const {row}=JSON.parse(read('.cache/solo/'+Math.floor(index/100)*100+'.json')).rows.find(r=>r.row_idx===index)
  const text=row.text.trim(),hash=sha(text)
  assert(row.review_result&&!row.deleted&&!row.synthetic&&!row.parent_id&&row.role==='prompter')
  assert(!used.includes(row.message_id)&&!used.includes(hash)&&!seen.has(hash)&&!text.includes('<|'))
  seen.add(hash)
  prompts[index]=text
  const spare=i>=30,cap=spare?128:128<<(i%3)
  const order=Array.from(orders[(Math.floor(i/3)+2*(i%3))%6],k=>({l:'lab',p:'prior',u:'uzu'})[k])
  return {index,cap,spare,order,id:row.message_id,lang:row.lang,hash}
})
const data=JSON.stringify(prompts)
const manifest={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:'validation',sha256:sha(data),list}
const file='research/uzu-force/sources.json'
if(process.argv[2]==='freeze')writeFileSync(file,JSON.stringify(manifest,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(JSON.parse(read(file)),manifest)
writeFileSync('.cache/uzu/force/'+manifest.sha256+'.json',data)
