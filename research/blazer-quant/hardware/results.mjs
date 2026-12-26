// Archive each request separately. Compare equal-length replies within one model.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {join} from 'node:path'
const [dir,...names]=process.argv.slice(2)
assert([2,3].includes(names.length))
const runs=Array.from({length:2*names.length},(_,i)=>JSON.parse(readFileSync(join(dir,'chats',i+'.json'))))
const first=runs[0]
const cases=r=>r.rows.slice(2).map(x=>[x.name,x.prompt,x.generated])
assert.deepEqual(cases(first).map(x=>x[2]),[64,64,64])
for(const r of runs){
  assert.deepEqual(cases(r),cases(first))
  assert.deepEqual(r.settings,first.settings)
  assert.equal(r.fit,first.fit)
}
assert.equal(new Set(runs.map(r=>r.model)).size,names.length)
const groups=names.map((name,i)=>{
  const pair=[runs[i],runs.at(-1-i)]
  assert.equal(pair[0].model,pair[1].model)
  if (names.length===3) assert(pair[0].model.includes(['Ora','Blazer','UD-IQ2'][i]))
  else assert(pair[0].model.endsWith(['Blazer-Q4.gguf','Blazer-M4-Q4.gguf'][i]))
  const rows=pair.flatMap(r=>r.rows.slice(2))
  const median=k=>{
    const a=rows.map(x=>x[k]).sort((a,b)=>a-b)
    assert(a.length===6 && a.every(v=>v>0))
    return (a[2]+a[3])/2
  }
  return {name,model:pair[0].model,first:median('first_s'),tps:median('tps'),total:median('seconds'),
    peakMiB:Math.max(...pair.map(x=>x.peak_mib)),extract:pair.map(x=>x.rows[1].answer),times:rows.map(r=>r.seconds)}
})
const candidate=groups.find(g=>g.name.includes('Blazer') && !g.name.includes('control'))
for(const g of groups) {
  const ratios=g.times.map((s,i)=>candidate.times[i]/s)
  console.log(g.name,g.first.toFixed(3),g.tps.toFixed(2),g.total.toFixed(3),g.peakMiB,g.extract,
      'candidate/geomean',Math.exp(ratios.reduce((s,r)=>s+Math.log(r),0)/6),'wins',ratios.filter(r=>r<1).length)
}
writeFileSync(join(dir,'results.json'),JSON.stringify(groups,null,2)+'\n')
