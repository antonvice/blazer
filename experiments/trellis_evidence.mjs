// Recheck the frozen evidence without the model. Pass the local trace prefix
// as argument two to also verify the unarchived text against the Uzu release.
import {readFileSync,writeFileSync,existsSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {median,sum} from './step_stats.mjs'
const dir=process.argv[2]||'research/uzu-long'
const lines=file=>readFileSync(file+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
const data=name=>lines(dir+'/'+name)
const release=lines('research/uzu/chats'),tasks=data('final')
const checks=JSON.parse(readFileSync(dir+'/verified.json'))
assert(checks.ok&&checks.matrices===129&&checks.outputs===1380352)
const attn=tasks.flatMap(({task})=>{
  if(process.argv[3]){
    const reply=JSON.parse(readFileSync(process.argv[3]+task+'/response.json')).choices[0].message.content
    const sha=createHash('sha256').update(reply).digest('hex')
    const refs=release.filter(r=>r.task===task&&r.arm==='uzu')
    assert(refs.length===2&&refs.every(r=>r.sha===sha))
  }
  const frames=data('attn-'+task)
  assert.equal(frames.length,17*8)
  let pos=0
  for(const [i,r] of frames.entries()){
    assert.equal(r.layer,i%8*4+3)
    assert.equal(r.position,pos)
    if(i>=8)assert.equal(r.tokens,1)
    assert.equal(r.path,r.tokens>32?'matrix':r.position>=32?'split':'direct')
    if(i%8===7)pos+=r.tokens
    for(const k of ['q_codes','q_scales','k_codes','k_scales','v_codes','v_scales','attention'])assert.equal(r[k],0)
  }
  return frames
})
assert.equal(tasks.length,6)
const paths={}
for(const [name,a] of Object.entries(Object.groupBy(attn,r=>r.path))){
  const tokens=sum(a,r=>r.tokens)
  paths[name]={calls:a.length,codes:tokens*6144,scales:tokens*24,outputs:tokens*4096,
    maxPosition:Math.max(...a.map(r=>r.position+r.tokens-1))}
}
const paired=data('pair'),load=data('load').filter(r=>r.round!==0)
assert(paired.length===18&&paired.every(r=>r.equal)&&load.length===8)
function compare(a,trial,reference,key,by){
  const base=a.filter(reference),test=a.filter(trial)
  assert.equal(base.length,test.length)
  const savings=test.map(t=>{
    const [b,...rest]=base.filter(r=>r.round===t.round&&r.task===t.task)
    assert(b&&!rest.length)
    assert.deepEqual(b.tokens,t.tokens)
    return 100*(1-t[key]/b[key])
  })
  const med=x=>median(x.map(r=>r[key]))
  return {[by[0]]:med(base),[by[1]]:med(test),wins:savings.filter(v=>v>0).length,
    pairs:test.length,medianSavedPct:median(savings)}
}
const out={paths,calibrationMatches:tasks.filter(t=>t.reference.every(Boolean)).map(t=>t.task),
  directMs:compare(paired,r=>r.rows===11,r=>r.rows===8,'decode_ms',['hash4','pair4']),
  bestMs:compare(paired,r=>r.rows===11,r=>r.rows===2,'decode_ms',['expanded','pair4']),
  loadMs:compare(load,r=>r.mojo,r=>!r.mojo,'loadMs',['cpu','mojo']),
  processMs:compare(load,r=>r.mojo,r=>!r.mojo,'processMs',['cpu','mojo'])}
if(existsSync(dir+'/final/extended.jsonl')){
  const sample=data('final/extended')
  const stock=data('final/chats').find(r=>r.arm==='uzu'&&r.index===1753)
  assert.equal(stock.n,512)
  const positions=[0]
  for(let p=stock.input;p<stock.input+512;p++)
    if(p%32===0||p%32===31||p>=stock.input+510)positions.push(p)
  assert.equal(sample.length,positions.length*8)
  for(const [i,r] of sample.entries()){
    assert.equal(r.layer,i%8*4+3)
    assert.equal(r.position,positions[Math.floor(i/8)])
    assert.equal(r.tokens,i<8?stock.input:1)
    assert.equal(r.path,i<8?'matrix':'split')
    for(const k of ['q_codes','q_scales','k_codes','k_scales','v_codes','v_scales','attention'])assert.equal(r[k],0)
  }
  if(process.argv[4]){
    const text=JSON.parse(readFileSync(process.argv[4]+'/response.json')).choices[0].message.content
    assert.equal(createHash('sha256').update(text).digest('hex'),stock.sha)
  }
  out.extended={row:stock.index,calls:sample.length,positions,outputs:sum(sample,r=>r.tokens*4096)}
}
writeFileSync(dir+'/evidence.json',JSON.stringify(out,null,2)+'\n')
