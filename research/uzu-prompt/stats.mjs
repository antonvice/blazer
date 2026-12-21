// Run this and plot.mjs from the project root. Positive percentages mean less time.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median} from '../../experiments/step_stats.mjs'
const root=new URL('.',import.meta.url)
const file=name=>readFileSync(new URL(name,root),'utf8')
const rows=name=>file(name+'.jsonl').trim().split('\n').map(JSON.parse)
const pct=(a,b)=>100*(1-b/a)
function comparison(pairs,k='ttft',cluster='key'){
  const values=pairs.map(([a,b])=>pct(a[k],b[k]))
  const groups=Object.values(Object.groupBy(values,(_,i)=>pairs[i][0][cluster]))
  let seed=84275
  const samples=Array.from({length:10000},()=>median(groups.flatMap(()=>{
    seed=(Math.imul(seed,1664525)+1013904223)>>>0
    return groups[Math.floor(seed*groups.length/4294967296)]
  }))).sort((a,b)=>a-b)
  return {n:pairs.length,groups:groups.length,wins:values.filter(x=>x>0).length,ten:values.filter(x=>x>=10).length,
    before:median(pairs.map(([a])=>a[k])),after:median(pairs.map(([,b])=>b[k])),
    saved:median(values),ci:[samples[249],samples[9749]]}
}
const both=(pairs,cluster)=>Object.fromEntries(['ttft','ms'].map(k=>[k,comparison(pairs,k,cluster)]))
const result={}
for(const [test,count,arms] of [['screen',80,['old','double','metal4','half']],['tile',126,['chunk','layer','split']],['ab',84,['chunk','layer','u32']]]){
  const data=rows(test)
  assert.equal(data.length,count)
  const by=Object.values(Object.groupBy(data,r=>r.key+'/'+r.pass)).map(g=>{
    assert.equal(new Set(g.map(r=>JSON.stringify([r.hash,r.n,r.tokens]))).size,1)
    assert.equal(new Set(g.map(r=>r.arm)).size,arms.length)
    return Object.fromEntries(g.map(r=>[r.arm,r]))
  })
  result[test]={}
  for(const [a,b] of [...arms.slice(1).map(b=>[arms[0],b]),[arms[1],arms[2]]])
    result[test][a+'-'+b]=both(by.map(g=>[g[a],g[b]]))
}
const dispatch=rows('dispatch')
assert.equal(dispatch.length,48)
const tests4=Object.values(Object.groupBy(dispatch,r=>r.key+'/'+r.pass)).map(g=>{
  assert.equal(g.length,2)
  assert.deepEqual(g[0].tokens,g[1].tokens)
  return [g.find(r=>r.arm==='serial'),g.find(r=>r.arm==='metal4')]
})
result.dispatch=both(tests4)
const follow=rows('followup')
assert.equal(follow.length,12)
const turns=follow.map(({key,first,cold,warm})=>{
  assert.equal(cold.ids,warm.ids)
  assert.deepEqual(cold.tokens,warm.tokens)
  assert.equal(cold.cached,0)
  assert([0,first.n].includes(warm.cached))
  return [{...cold,key},{...warm,key}]
})
result.followup=both(turns)
result.hits=both(turns.filter(([,b])=>b.cached))
result.byChat=Object.entries(Object.groupBy(turns,([a])=>a.key)).map(([key,group])=>{
  assert.equal(group.length,2)
  return {key,n:group[0][0].n,reused:group[0][1].cached,cold:median(group.map(([a])=>a.ttft)),warm:median(group.map(([,b])=>b.ttft))}
})
const parity=rows('parity')
assert.equal(parity.length,744)
for(const r of parity){
  for(const k of ['conv','state','logits'])assert.equal(r[k].bad,0)
  assert.equal(r.predicted,r.argmax)
  if(r.uzu!==-1)assert.equal(r.predicted,r.uzu)
}
const tests=rows('sessions-final')
assert.equal(tests.length,18)
assert(tests.every(r=>r.matched===57))
const sessions=rows('sessions')
assert.equal(sessions.length,18)
for(const [i,r] of sessions.entries()){
  assert(r.ok&&(!i||Date.parse(r.begin)>=Date.parse(sessions[i-1].end)))
  assert(r.exit===0||r.arm==='uzu'&&r.signal==='SIGTERM')
}
for(const name of ['chats','one']){
  const data=rows(name)
  assert.equal(data.length,90)
  if(name==='chats'){
    const logs=file('server.log').split('\n').filter(x=>x.includes('] completed in'))
    assert.equal(logs.length,66)
    const timed=logs.filter((_,i)=>i%11>0&&i%11<=5)
    data.filter(r=>r.arm==='uzu').forEach((r,i)=>{
      const [,n,t,rate]=timed[i].match(/prompt (\d+) tok \(0 cached.*ttft ([.\d]+)s, decode 8 tok @ ([.\d]+)/)
      assert.equal(r.input,+n)
      assert.equal(r.ttft,1000*t)
      r.worker=r.ttft+7000/rate
    })
  }
  const groups=Object.values(Object.groupBy(data,r=>r.index)).map(g=>Object.fromEntries(g.map(r=>[r.arm,r])))
  assert.equal(groups.length,30)
  for(const {lab,prior,uzu} of groups){
    assert.equal(lab.ids,prior.ids)
    assert.equal(lab.tokens,prior.tokens)
    assert.equal(lab.input,uzu.input)
    assert.equal(prior.sha,lab.sha)
    assert.equal(lab.n,uzu.n)
  }
  const out=result[name]={}
  for(const [a,b] of [['prior','lab'],['uzu','lab'],['uzu','prior']]){
    const pairs=groups.map(g=>[g[a],g[b]])
    out[a+'-'+b]={...both(pairs,'block'),identical:pairs.filter(([p,q])=>p.sha===q.sha).length}
  }
  out.lengths=groups.map(g=>g.lab.n)
  out.remainder=Object.fromEntries(['prior','lab','uzu'].map(a=>[a,median(data.filter(r=>r.arm===a).map(r=>r.ms-r.ttft))]))
  if(name==='chats'){
    out.memory=Object.fromEntries(['prior','lab','uzu'].map(a=>[a,median(data.filter(r=>r.arm===a).map(r=>r.footprint))]))
    out.backend=comparison(groups.map(({prior,lab})=>[prior,lab]),'worker','block')
    out.estimated=comparison(groups.map(({uzu,lab})=>[uzu,lab]),"worker","block")
    out.parts=Object.entries(Object.groupBy(groups,g=>g.lab.input<=32?'short':g.lab.input<=64?'middle':'long'))
      .map(([bucket,rows])=>({bucket,...comparison(rows.map(g=>[g.prior,g.lab]),'ttft','block')}))
  }
}
const summary=JSON.stringify(result,(_,v)=>typeof v==='number'?Math.round(v*1000)/1000:v,2)
writeFileSync(new URL('stats.json',root),summary+'\n')
console.log(summary)
