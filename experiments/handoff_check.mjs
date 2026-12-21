import assert from 'node:assert/strict'
import {readFileSync as read,readdirSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {state,metrics} from './replay_state.mjs'

const [root,out]=process.argv.slice(2)
const control=root+'/control/', test=root+'/four/'
const hash=b=>createHash('sha256').update(b).digest('hex')
function identical(file) {
  const a=read(control+file), b=read(test+file)
  assert(a.equals(b),file+' differs')
  return {bytes:a.length,sha256:hash(a)}
}
const [ref,alt]=[control,test].map(d=>JSON.parse(read(d+'response.json')))
for(const r of [ref,alt]){
  assert.equal(r.usage.completion_tokens,96)
  assert.equal(r.timings.cache_n,0)
  assert.equal(r.choices[0].text,ref.choices[0].text)
}
const marks=(dir,key)=>read(dir+'log','utf8').split('\n').filter(s=>s.startsWith(key+' '))
const direct=marks(test,'LAB_DIRECT').map(s=>JSON.parse(s.slice(11)))
const quads=marks(test,'LAB_QUAD')
assert.deepEqual(quads,marks(control,'LAB_QUAD'))
assert.equal(direct[0][0],ref.usage.prompt_tokens)
assert.equal(direct.filter(([n])=>n===4).length,quads.length)
assert(direct.every(([n,off,bytes])=>off===0 && bytes===n*10240))
assert(marks(test,'LAB_TRIM').length)
assert.equal(marks(control,'LAB_DIRECT').length,0)
const prompt=identical('prompt.f32')
assert.equal(prompt.bytes,direct[0][2])
const caches=d=>readdirSync(d).filter(x=>/^draft-\d+\.state$/.test(x)).sort()
assert.deepEqual(caches(control),caches(test))
assert(caches(test).length>=quads.length && quads.length>3)
const snapshots=[0,1,2,3].map(hits=>{
  const key='kept-'+hits
  const saved=identical(key+'.state')
  const row=state(read(test+key+'.state'),4)
  assert.equal(row.pending,hits+1)
  const logits=['first','second','third','fourth'].map(name=>{
    const file=key+'.'+name+'.f32'
    const result=identical(file)
    const {greedy}=metrics(read(control+file),read(test+file),true)
    return {...result,token:greedy[0]}
  })
  return {hits,pos:row.pos,saved,logits}
})
const report={prompt,direct,quads:quads.length,snapshots,draft:caches(test).map(f=>({file:f,...identical(f)})),
              textSHA:hash(ref.choices[0].text)}
writeFileSync(out+'/handoff-parity.json',JSON.stringify(report,null,2)+'\n')
console.log(report.quads,'full passes, 16 logit rows, four recurrent snapshots and',report.draft.length,'draft caches identical')
