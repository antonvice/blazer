// Compare four verification logits and the retained prefix after 0..3 hits.
import fs from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
import {state,metrics} from './replay_state.mjs'
const [base,out,mode]=process.argv.slice(2)
const arms=['control','four']
const load=(a,f)=>fs.readFileSync(base+'/'+a+'/'+f)
const read=f=>arms.map(a=>load(a,f))
const sha=b=>createHash('sha256').update(b).digest('hex')
const replies=read('response.json').map(b=>JSON.parse(b))
assert.equal(replies[0].choices[0].text,replies[1].choices[0].text)
for(const r of replies){
  assert.equal(r.usage.completion_tokens,96)
  assert.equal(r.timings.cache_n,0)
  assert.equal(r.timings.draft_n,replies[0].timings.draft_n)
  assert.equal(r.timings.draft_n_accepted,replies[0].timings.draft_n_accepted)
}
const logs=read('log').map(b=>b.toString())
const marks=k=>logs.map(l=>l.split('\n').filter(v=>v.startsWith(k+' ')))
const [quad,other]=marks('LAB_QUAD')
assert(quad.length>3)
assert.deepEqual(quad,other)
const [orig,used]=marks('LAB_V4')
assert.equal(orig.length,0)
const ffn=mode.startsWith('ffn')
assert.equal(used.length,quad.length*(ffn?32:1))
assert(used.every(s=>s.startsWith('LAB_V4 '+mode+' ')))
if(ffn)for(let i=0;i<32;i++)assert.equal(used.filter(s=>s.endsWith('ffn_swiglu-'+i)).length,quad.length)
const [snapshots,changed]=marks('LAB_SNAPSHOT')
assert.equal(snapshots.length,4)
assert.deepEqual(snapshots,changed)
const graph=marks('LAB_GRAPH')[0].map(s=>JSON.parse(s.slice('LAB_GRAPH '.length)))
const verify=graph.filter(g=>g[0]===4&&g[5]===248320)
assert.equal(verify.length,quad.length)
assert(verify.every(g=>g[2]===verify[0][2]&&g[4]===521472000))
const report={mode,quad,snapshots,dispatches:used.length,graph,outputSHA:sha(replies[0].choices[0].text),states:[]}
const drafts=arms.map(a=>fs.readdirSync(base+'/'+a).filter(f=>/^draft-\d+\.state$/.test(f)).sort())
assert.deepEqual(drafts[0],drafts[1])
assert(drafts[0].length>=quad.length)
report.draftCaches=drafts[0].map(f=>({file:f,sha256:read(f).map(sha)}))
report.prompt=metrics(...read('prompt.f32'),false)
assert.equal(report.prompt.peak,0)
for(let i=0;i<4;i++){
  const name='kept-'+i
  const buffers=read(name+'.state')
  const [a,b]=buffers.map(raw=>state(raw,4))
  assert(a.header.equals(b.header))
  assert.equal(a.pending,i+1)
  const recurrent=metrics(a.floats,b.floats,false)
  assert(recurrent.relative_l2<0.001)
  const logits=['first','second','third','fourth'].map(k=>{
    const scores=metrics(...read(name+'.'+k+'.f32'),true)
    assert.equal(scores.greedy[0],scores.greedy[1])
    assert(scores.peak<0.01 && scores.relative_l2<0.0001)
    return scores
  })
  report.states.push({accepted:i,pos:a.pos,pending:a.pending,logits,recurrent,sha256:buffers.map(sha)})
}
if(!ffn)for(const pair of [...report.states,...report.draftCaches])assert.equal(pair.sha256[0],pair.sha256[1])
fs.writeFileSync(out,JSON.stringify(report,null,2)+'\n')
console.log(mode,quad.length,'full passes, four acceptance cases, peak absolute logit difference',
  Math.max(...report.states.flatMap(s=>s.logits.map(l=>l.peak))))
