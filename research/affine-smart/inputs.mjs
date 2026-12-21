import {readFileSync,writeFileSync,readdirSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'),hash=s=>createHash('sha256').update(s).digest('hex')
const late=process.argv.includes('--late'),name='affine-smart/'+(late?'late/':'')
const a='research/'+name,d='.cache/'+name,file=a+'sources.json'
const past=readdirSync('research',{recursive:true}).filter(f=>f.endsWith('sources.json')&&f!==name+'sources.json')
const prior=past.map(f=>read('research/'+f)).join(''), prompts={},seen=new Set(),list=[]
const rows=Array.from({length:20},(_,i)=>JSON.parse(read(d+'inputs/'+((late?4000:2000)+100*i)+'.json')).rows).flat()
for(const {row:r,row_idx:index} of rows.map(x=>({...x,key:hash('affine-smart/'+(late?'v2/':'v1/')+x.row.message_id)})).sort((a,b)=>a.key.localeCompare(b.key))){
  if(!r.review_result||r.deleted||r.synthetic||r.parent_id||r.role!=='prompter')continue
  const text=r.text.trim(),h=hash(text)
  if(text.length<96||text.length>400||text.includes('<|')||seen.has(h)||prior.includes(r.message_id)||prior.includes(h))continue
  seen.add(h)
  prompts[index]=text
  list.push({limit:[128,256,512][list.length%3],index,id:r.message_id,lang:r.lang,hash:h})
  if(list.length===60)break
}
assert.equal(list.length,60)
const raw=JSON.stringify(prompts)
const manifest={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:'train',sha256:hash(raw),list}
if(!existsSync(file))writeFileSync(file,JSON.stringify(manifest,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(JSON.parse(read(file)),manifest)
writeFileSync(d+'prompts.json',raw)
console.log(past.length,'prior manifests',list.map(x=>x.lang).join(' '))
