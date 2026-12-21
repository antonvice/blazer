// One observation is the median of 30 interleaved sets in one process.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const [src,out] = process.argv.slice(2)
fs.mkdirSync(out,{recursive:true})
const median = a => {
  const v = [...a].sort((a,b)=>a-b), n=v.length
  assert(n && v.every(Number.isFinite))
  return (v[Math.floor((n-1)/2)]+v[Math.floor(n/2)])/2
}
const arms=['marker','copy','stock','mojo','striped']
const bytes=[0,2*64*1024**2,2*13271040,2*9216*40*40,2*9216*40*40]
const runs=[]
for(let i=1;i<=6;i++) {
  const raw=fs.readFileSync(src+'/run-'+i+'.txt','utf8')
  const lines=raw.trim().split('\n').map(l=>l.split(/\s+/))
  const [label,pack]=lines.shift()
  assert.equal(label,'stripe_ns')
  const [rows,maxAbs,l2]=lines.pop().map(Number)
  assert(rows===9216 && maxAbs<1e-5 && l2<1e-4 && lines.length===300)
  const sets=Array.from({length:30},()=>({}))
  for(const row of lines){
    const [r,op,n,submit,wall]=row.map(Number), k=arms[op]+n
    assert(arms[op] && [1,8].includes(n) && !sets[r][k] && wall>0 && wall>=submit && submit>=0)
    sets[r][k]={submit:submit/n/1000,us:wall/n/1000,gbps:bytes[op]*n/wall}
  }
  assert(sets.every(set=>Object.keys(set).length===10))
  const times=Object.fromEntries(Object.keys(sets[0]).map(key=>[key,
    Object.fromEntries(['us','submit','gbps'].map(m=>[m,median(sets.map(s=>s[key][m]))]))]))
  const pairs={}
  for(const [a,b] of [['striped1','mojo1'],['striped8','mojo8'],['striped1','stock1'],['striped8','stock8'],
      ['mojo1','stock1'],['mojo8','stock8'],...arms.map(a=>[a+'8',a+'1'])]){
    pairs[a+'_vs_'+b]=median(sets.map(s=>s[a].us/s[b].us))
  }
  runs.push({i,pack_ms:Number(pack)/1e6,maxAbs,l2,times,pairs})
  fs.writeFileSync(out+'/run-'+i+'.txt',raw)
}
const times=Object.fromEntries(Object.keys(runs[0].times).map(key=>[key,
  Object.fromEntries(['us','submit','gbps'].map(m=>[m,median(runs.map(r=>r.times[key][m]))]))]))
const pairs=Object.fromEntries(Object.keys(runs[0].pairs).map(key=>[key,{
  pct:100*(median(runs.map(r=>r.pairs[key]))-1),wins:runs.filter(r=>r.pairs[key]<1).length}]))
const result={times,pairs,pack_ms:median(runs.map(r=>r.pack_ms)),runs}
fs.writeFileSync(out+'/summary.json',JSON.stringify(result,null,2)+'\n')
console.log(JSON.stringify({times,pairs}))
