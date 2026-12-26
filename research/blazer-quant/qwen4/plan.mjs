import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'

const [dir,mode]=process.argv.slice(2)
const load=f=>readFileSync(dir+'/'+f,'utf8').trim().split('\n')
const maps=['ora','unsloth'].map(k=>new Map(readFileSync(new URL(k+'.txt',import.meta.url),'utf8')
  .trim().split('\n').map(r=>{const [n,t,b]=r.split(' ');return [n,[t,+b]]})))
const options=new Map()
for(const part of [1,2]) {
  const rows=load('part'+part+'.txt')
  assert.equal(rows.pop(),'# complete 60')
  assert.equal(rows.length,120)
  for (const row of rows){
    const [name,kind,b,m,t,id,prior]=row.split(' ')
    assert(/^blk\.([0-9]|[1-3][0-9])\.ffn_(down|up|gate)_exps\.weight$/.test(name))
    assert.deepEqual(maps[id].get(name),[kind,+b])
    assert(+prior>=+m && +t>=+m && +m>=0)
    const bySource=options.get(name)??[]
    assert(!bySource[id])
    bySource[id]={name,kind,bytes:+b,mean:+m,tail:+t,prior:+prior,id:+id,loss:.75*m+.25*t}
    options.set(name,bySource)
  }
}
assert.equal(options.size,120)
const best=new Map()
for(const pair of options.values()){
  assert(pair[0] && pair[1])
  for(const r of pair){
    const key=r.name+' '+r.kind
    if(!best.has(key) || best.get(key).loss>r.loss) best.set(key,r)
  }
}
if(mode==='score'){
  const scores=[...best.values()].map(r=>[r.name,r.kind,r.bytes,r.mean,r.tail].join(' '))
  writeFileSync(dir+'/scores.txt',scores.join('\n')+'\n# complete 120\n')
} else {
  assert.equal(mode,'plan')
  const selected=load('types.txt').map(x=>{
    const key=x.replaceAll('\\.','.').replace('^','').replace('$=',' ')
    const r=best.get(key)
    assert(r)
    return r
  })
  assert.equal(new Set(selected.map(r=>r.name)).size,120)
  const plans=[...maps.map((_,j)=>[...options.values()].map(p=>p[j])),selected]
  for(const [i,plan] of plans.entries()){
    const sum=f=>plan.reduce((s,x)=>s+f(x),0)
    console.log(['ora','unsloth','blazer'][i],{bytes:sum(x=>x.bytes),fromUnsloth:sum(x=>x.id),
      before:sum(x=>x.prior)/120,after:sum(x=>x.mean)/120})
  }
  writeFileSync(dir+'/plan.txt',selected.map(r=>[r.name,r.kind,r.id].join(' ')).join('\n')+'\n')
}
