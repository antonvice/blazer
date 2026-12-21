// Read the partial-only, one-cell state format of this pinned Qwen build.
// Compare float payloads separately from metadata. Reject unfamiliar layouts.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {createHash} from 'node:crypto'
import {state,metrics} from './replay_state.mjs'
const [dir,out]=process.argv.slice(2)
const read=(arm,f)=>fs.readFileSync(dir+'/'+arm+'/'+f)
const digest=x=>createHash('sha256').update(x).digest('hex')
const candidate=process.argv[4] ?? 'mojo'
assert(['mojo','fresh','short','kv','q6'].includes(candidate))
const arms=['control',candidate]
const responses=arms.map(a=>JSON.parse(read(a,'response.json')))
const texts=responses.map(r=>r.choices[0].text)
assert.equal(texts[0],texts[1])
for(const r of responses){
  assert(r.usage.completion_tokens===12 && r.timings.cache_n===0)
  assert(r.timings.draft_n===responses[0].timings.draft_n && r.timings.draft_n_accepted===responses[0].timings.draft_n_accepted)
}
assert(!read('control','log').toString().includes('LAB_AIR dispatch'))
const hits=[...read(candidate,'log').toString().matchAll(/LAB_AIR dispatch .* ffn_swiglu-(\d+)/g)]
const layers=Array.from({length:33},(_,i)=>hits.filter(m=>Number(m[1])===i).length)
if(candidate==='mojo') assert(layers.slice(0,32).every(n=>n===responses[1].timings.draft_n))
const marks=arms.map(a=>read(a,'log').toString().split('\n').filter(x=>x.startsWith('LAB_SNAPSHOT')))
assert.deepEqual(marks[0],marks[1])
assert.equal(marks[0].length,2)
const report={text:texts[0],snapshots:marks[0],dispatchesPerLayer:layers,sha256:{}}
if(candidate!=='mojo'){
  delete report.dispatchesPerLayer
  const h=arms.map(a=>read(a,'prompt.f32'))
  report.prompt=metrics(...h,false)
  assert.equal(report.prompt.count,48*2560)
  report.graphs={}
  report.proposals={}
  for(const [i,a] of arms.entries()){
    const log=read(a,'log').toString().split('slot launch_slot_').at(-1)
    const markers=k=>[...log.matchAll(new RegExp(k+' (\\[[0-9,]+\\])','g'))].map(m=>JSON.parse(m[1]))
    report.sha256[a+'/prompt.f32']=digest(h[i])
    const batches=markers('LAB_HIDDEN').map(([n,w])=>{assert.equal(w,2560);return n})
    assert.deepEqual(batches,i||candidate==='q6'?[48]:[44,4])
    const states=fs.readdirSync(dir+'/'+a).filter(f=>/^draft-\d+\.state$/.test(f)).sort()
    assert.equal(states.length,responses[i].timings.draft_n+batches.length)
    for(const f of states){
      const b=read(a,f)
      assert(b.length>10000)
      report.sha256[a+'/'+f]=digest(b)
    }
    report.graphs[a]=markers('LAB_GRAPH')
    if(a==='q6') {
      report.dispatches=log.match(/^LAB_Q6 four .*$/gm)??[]
      assert.equal(report.dispatches.length,responses[i].timings.draft_n)
      assert(!log.includes('LAB_AIR unavailable'))
    }else assert(report.graphs[a].length)
    const pairs=report.proposals[a]=markers('LAB_PAIR')
    assert.equal(pairs.length,responses[i].timings.draft_n)
    assert.deepEqual(pairs.slice(0,2),report.proposals.control.slice(0,2))
    if(a==='q6')assert.deepEqual(pairs,report.proposals.control)
  }
}
for(const name of ['accepted','rejected']){
  const get=file=>arms.map(arm=>{
    const v=read(arm,name+'.'+file)
    report.sha256[arm+'/'+name+'.'+file]=digest(v)
    return v
  })
  const [a,b]=get('state').map(b=>state(b))
  assert(a.header.equals(b.header))
  assert.equal(a.pending,name==='accepted'?2:1)
  report[name]={pos:a.pos,pending:a.pending,first:metrics(...get('first.f32'),true),second:metrics(...get('second.f32'),true),
    recurrent:metrics(a.floats,b.floats,false)}
}
if(candidate==='q6'){
  for(const [file,hash] of Object.entries(report.sha256))if(file.startsWith('q6/')&&!file.endsWith('.f32'))
    assert.equal(hash,report.sha256[file.replace('q6/','control/')])
  assert.equal(report.prompt.peak,0)
  for(const name of ['accepted','rejected'])for(const k of ['first','second'])
    assert(report[name][k].peak<0.001 && report[name][k].relative_l2<1e-5)
}
fs.writeFileSync(out,JSON.stringify(report,null,2)+'\n')
for(const key of ['accepted','rejected']){
  const m=report[key]
  console.log(key,m)
  for(const row of [m.first,m.second]) assert.equal(row.greedy[0],row.greedy[1])
  if(candidate!=='mojo') for(const row of [report.prompt,m.first,m.second,m.recurrent]) assert(row.relative_l2<0.01)
}
