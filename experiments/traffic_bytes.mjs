// Check the submitted Metal graphs and the separate Mojo read benchmark.
import assert from 'node:assert/strict'
import fs from 'node:fs'
const [dir,out,first]=process.argv.slice(2)
const read=f=>fs.readFileSync(f,'utf8').trim()
const files=['fresh','short','kv'].map(k=>JSON.parse(read(out+'/'+k+'.json')))
const graphs=Object.assign({},...files.map(x=>x.graphs))
const footprint={}
for(const [arm,graph] of Object.entries(graphs)){
  // rows, quantized matrix operations, logical matrix bytes, FFN bytes, vocabulary bytes, vocabulary rows
  const prompt=arm==='control'?[44,4]:[48]
  const pre=graph.slice(0,prompt.length*2)
  const decode=graph.slice(pre.length)
  assert.deepEqual(pre.map(g=>g[0]),prompt.flatMap(n=>[n,n]))
  assert.equal(decode.length,21)
  const step=decode.slice(0,3)
  for(let j=0;j<7;j++) assert.deepEqual(decode.slice(3*j,3*j+3),step)
  const [draft,target,update]=step
  assert.deepEqual(step.map(g=>g[0]),[1,2,2])
  assert.equal(target[5],248320)
  assert.equal(draft[5],arm==='kv'||arm==='short'?65536:248320)
  assert.equal(draft[4],draft[5]*2100)
  assert.equal(update[1],arm==='kv'?3:8)
  assert.equal(update[4],0)
  assert.deepEqual(pre.at(-1).slice(1),update.slice(1))
  const bytes=a=>a.reduce((n,x)=>n+x[2],0)
  footprint[arm]={prompt:bytes(pre),draft:draft[2],head:draft[4],verify:target[2],update:update[2],
    step:bytes(step),request:bytes(graph)}
}
const runs=[first,dir+'/read.txt'].filter(Boolean).flatMap((file,i)=>
  read(file).split('\n').map(line=>[...line.split(' ').map(Number),i+1]))
const median=a=>{const v=a.toSorted((a,b)=>a-b);return (v[v.length/2-1]+v[v.length/2])/2}
const bandwidth=[]
for(const size of [521472000,137625600])for(const depth of [1,4]){
  const rows=runs.filter(x=>x[1]===size&&x[2]===depth)
  assert.deepEqual(rows.map(v=>v[0]),Array.from({length:first?48:24},(_,i)=>i%24))
  assert(rows.every(v=>v[3]>0 && v.length===5))
  const gbps=rows.map(v=>size*depth/v[3])
  bandwidth.push({size,depth,median_gbps:median(gbps),median_ms:median(rows.map(v=>v[3]/depth/1e6)),gbps})
}
assert.equal(runs.length,first?192:96)
for(const arm of ['fresh','short','kv']){
  const f=files.find(x=>arm in x.graphs)
  assert.deepEqual(f.proposals[arm],f.proposals.control)
  for(const [path,hash] of Object.entries(f.sha256))if(path.startsWith(arm+'/'))
    assert.equal(hash,files[0].sha256[path.replace(arm+'/','fresh/')])
}
fs.writeFileSync(out+'/bandwidth.json',JSON.stringify({footprint,bandwidth,runs},null,2)+'\n')
console.table(footprint)
console.table(bandwidth.map(({gbps,...rest})=>rest))
