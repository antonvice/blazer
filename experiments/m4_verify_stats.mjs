// Interleave the same two input vectors on stock and the Mojo strategies.
import fs from 'node:fs'
import assert from 'node:assert/strict'
const [src,out] = process.argv.slice(2)
const pilot = process.argv.includes('--pilot')
const arms = process.argv.includes('--tile') ? ['stock','tile','mask','decoded','both'] :
  ['stock','separate','shared','decoded','deferred'].slice(0,
  pilot?3:process.argv.includes('--intermediate')?4:5)
const median = values => {
  const v = values.toSorted((a,b)=>a-b)
  assert(v.length && v.every(Number.isFinite))
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
const runs = []
const files = ['capture.json','tensors.sha256','compiler.txt']
assert.equal(JSON.parse(fs.readFileSync(src+'/capture.json')).steps,2)
for(let i=1;i<=6;i++){
  const file = 'run-'+i+'.txt'
  files.push(file)
  const sets = Array.from({length:pilot?36:40},()=>({}))
  const checks = {}
  for(const line of fs.readFileSync(src+'/'+file,'utf8').trim().split('\n')){
    const fields=line.split(/\s+/)
    if(fields[0]==='check'){
      const [,op,token,peak,l2]=fields.map(Number)
      const key=arms[op]+token
      assert(arms[op] && op>0 && [0,1].includes(token) && !checks[key])
      assert(peak>=0 && peak<1e-5 && l2>=0 && l2<=1e-4)
      checks[key]={peak,l2}
    } else {
      const [r,op,n,ns]=fields.map(Number), key=arms[op]+n
      assert(sets[r] && arms[op] && [1,8].includes(n) && ns>0 && !sets[r][key])
      sets[r][key]=ns/n/1000
    }
  }
  assert(Object.keys(checks).length===2*(arms.length-1) && sets.every(s=>Object.keys(s).length===2*arms.length))
  const us=Object.fromEntries(Object.keys(sets[0]).map(k=>[k,median(sets.map(s=>s[k]))]))
  const ratios={}
  for(const n of [1,8]) for(const [i,a] of arms.entries()) for(const b of arms.slice(0,i))
    ratios[a+n+'_vs_'+b+n]=median(sets.map(s=>s[a+n]/s[b+n]))
  runs.push({i,us,ratios,checks})
}
const us=Object.fromEntries(Object.keys(runs[0].us).map(k=>[k,median(runs.map(r=>r.us[k]))]))
const pairs=Object.fromEntries(Object.keys(runs[0].ratios).map(k=>[k,{
  pct:100*(median(runs.map(r=>r.ratios[k]))-1),wins:runs.filter(r=>r.ratios[k]<1).length}]))
const checks=runs.flatMap(r=>Object.values(r.checks))
const result={us,pairs,max_abs:Math.max(...checks.map(c=>c.peak)),max_l2:Math.max(...checks.map(c=>c.l2))}
fs.mkdirSync(out,{recursive:true})
for(const f of files) fs.copyFileSync(src+'/'+f,out+'/'+f)
fs.writeFileSync(out+'/summary.json',JSON.stringify({...result,runs},null,2)+'\n')
console.log(JSON.stringify(result))
