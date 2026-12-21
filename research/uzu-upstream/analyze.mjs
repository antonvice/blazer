import { readFileSync } from 'node:fs'
import assert from 'node:assert/strict'

const lines = path => readFileSync(path,'utf8').trim().split('\n').map(JSON.parse)
const median = a => {
  const xs = a.toSorted((x,y) => x-y)
  return (xs[Math.floor((xs.length-1)/2)] + xs[Math.floor(xs.length/2)])/2
}
function paired(base, trial) {
  const saved = trial.map((t,i) => 100*(1-t/base[i]))
  return {base:median(base),trial:median(trial),wins:saved.filter(x=>x>0).length,pairs:saved.length,saved_pct:median(saved)}
}
const gpu = lines(process.argv[2])
assert.equal(gpu.length,24)
for (const field of ['two_ms','eight_ms'])
  console.log(field,paired(gpu.map(r=>r.four_ms),gpu.map(r=>r[field])))
const pairs=[]
for(const path of process.argv.slice(3)) {
  const server = lines(path)
  assert.equal(server.length,20)
  for(const group of [0,2]) {
    const block = arm=>server.filter(r=>r.arm===arm && (r.block===group || r.block===group+1) && r.task!=='warm')
    const ref=block('base'), test=block('scratch')
    assert.equal(ref.length,4)
    assert.equal(test.length,4)
    ref.forEach((a,i)=>{
      const b=test[i]
      for(const key of ['task','input','n','sha256']) assert.equal(a[key],b[key],a.task+' '+key)
      pairs.push([a,b])
    })
  }
}
for(const key of ['ms','ttft_ms','footprint','rss','peak','decode']) {
  const values=i=>pairs.map(p=>p[i][key])
  if(key==='decode') console.log(key,{base:median(values(0)),trial:median(values(1))})
  else console.log(key,paired(values(0),values(1)))
}
