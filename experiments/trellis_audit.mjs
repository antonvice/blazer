// Analyze the Mojo AIR before Apple's final compilation. SSA values are not hardware registers.
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const d='.cache/uzu/force/',read=f=>readFileSync(f,'utf8')
const out=(file,data)=>writeFileSync(process.argv[2]+'/'+file+'.json',JSON.stringify(data,null,2)+'\n')
const sha=s=>createHash('sha256').update(s).digest('hex')
function air(name){
  const source=read(d+name+'.ll')
  const defs=s=>s.split('\n').filter(l=>/^  %[^ ]+ = /.test(l))
  const all=defs(source)
  const blocks=source.split(/^\d+: +;.*$/m).filter(b=>b.includes('load <16 x i8>'))
  assert.equal(blocks.length,1)
  const body=defs(blocks[0])
  // Local definitions only. Count a live vector as one value. Ignore cross-block uses.
  const ends=new Map()
  const active=new Set()
  let peak=0
  const names=body.map(l=>l.match(/%[\w.]+/g))
  names.forEach(([, ...args],i)=>args.forEach(a=>ends.set(a,i)))
  names.forEach(([dst,...args],i)=>{
    for(const a of args)if(ends.get(a)===i)active.delete(a)
    if(ends.has(dst))active.add(dst)
    peak=Math.max(peak,active.size)
  })
  return {name,sha256:sha(source),definitions:all.length,div64:all.filter(l=>l.includes('sdiv i64')).length,
    inner_definitions:body.length,local_live_peak:peak,activation_loads:body.filter(l=>l.includes('load <16 x i8>')).length,
    tape_loads:body.filter(l=>l.includes('load <4 x i16>')).length}
}
out('air',['p','s','t','v'].flatMap(op=>[26,46,47,48].map(kind=>air(op+kind))))
// Instrumentation cannot certify the release's internal values. Check its observable replies.
out('reference',['guitar','sphere','circuit','facts','travel','ethics','1766','1753'].map(task=>{
  const src=Number(task)?'uzu-long/final':'uzu'
  const release=read('research/'+src+'/chats.jsonl').trim().split('\n').map(JSON.parse)
    .filter(r=>r.arm==='uzu'&&(r.task??String(r.index))===task)
  const response=JSON.parse(read(d+task+'/response.json'))
  const hash=sha(response.choices[0].message.content)
  const {prompt_tokens,completion_tokens}=response.usage
  assert(release.length&&release.every(r=>r.sha===hash&&r.n===completion_tokens&&r.input===prompt_tokens))
  return {task,prompt_tokens,completion_tokens,sha256:hash,release_matches:release.length}
}))
