import {readFileSync,writeFileSync,readdirSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const hash=s=>createHash('sha256').update(s).digest('hex')
const read=f=>readFileSync(f,'utf8')
const seen=new Set()
for(const f of readdirSync('research',{recursive:true}).filter(s=>/(?:sources|fresh-sources|inputs).*json$/.test(s)&&!s.startsWith('uzu-lanes/'))){
 for(const id of read('research/'+f).match(/[a-f0-9]{64}|[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}/g)||[])seen.add(id)
}
const candidates=[]
for(let i=0;i<2000;i+=100)for(const {row:t,row_idx:index} of JSON.parse(read('.cache/uzu/decode/inputs/'+i+'.json')).rows){
 if(!t.review_result||t.deleted||t.synthetic||t.parent_id||t.role!=='prompter')continue
 const text=t.text.trim(),sha=hash(text)
 if(seen.has(t.message_id)||seen.has(sha)||text.includes('<|'))continue
 seen.add(sha)
 candidates.push({index,text,lang:t.lang,id:t.message_id,hash:sha})
}
const order=['lpu','pul','ulp','upl','plu','lup']
const ids=[12,702,360,323,94,303,257,1103,265,628,153,603,1173,327,58,829,206,418,210,809,962,945,427,987,1724,70,640,777,1033,1273]
const textById={}
const list=ids.map((index,i)=>{
 const entry=candidates.find(r=>index===r.index)
 assert(entry,String(index))
 const {text,...meta}=entry
 textById[index]=text
 const block=Math.floor(i/5)
 return {...meta,block,cap:128<<(i%3),order:Array.from(order[block],k=>({l:'lab',p:'prior',u:'uzu'})[k])}
})
const body=JSON.stringify(textById),sha256=hash(body)
assert.equal(Object.keys(textById).length,30)
const file='research/uzu-lanes/sources.json'
const manifest={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:'train',sha256,list}
if(process.argv.includes('freeze'))writeFileSync(file,JSON.stringify(manifest,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(JSON.parse(read(file)),manifest)
writeFileSync('.cache/uzu/lanes/'+sha256+'.json',body)
console.log('Pinned',sha256, [...new Set(list.map(g=>g.lang))])
