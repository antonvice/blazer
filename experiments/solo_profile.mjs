// Keep callback measurements separate from normal execution.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const [d,file]=process.argv.slice(2)
const sum=(rows,f)=>rows.reduce((acc,x)=>acc+f(x),0)
function run(name){
  const request=JSON.parse(readFileSync(d+'/'+name+'.jsonl'))
  const log=readFileSync(d+'/'+name+'.log','utf8').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).at(-1)
  const find=k=>[...log.matchAll(new RegExp(k+' (\\[[0-9,-]+\\])','g'))].map(m=>JSON.parse(m[1]))
  const steps=find('SOLO_STEP'), stages=find('LAB_STAGE')
  assert.equal(request.output_tokens,512)
  assert.equal(steps.length,stages.length)
  steps.forEach((s,i)=>assert.deepEqual(s.slice(1,3),stages[i].slice(0,2)))
  const groups=find('SOLO_GROUP')
  assert.equal(groups.length,name.startsWith('split-')?80:0)
  return {sha256:request.sha256,ms:request.ms,steps,stages,groups,prices:find('LAB_PRICE')}
}
const runs=Object.fromEntries(['plain','halt','split-plain','split-halt'].map(k=>[k,run(k)]))
assert.equal(new Set(Object.values(runs).map(r=>r.sha256)).size,1)
const start=Math.max(...[runs.halt,runs['split-halt']].map(r=>r.steps.find(s=>s[3])[0]))
for(const [key,r] of Object.entries(runs)){
  const i=r.steps.findIndex(s=>s[0]===start)
  assert(i>0)
  const post=r.steps.slice(i)
  post.forEach(([p,prompt,n,halt,id],j)=>{
    assert.deepEqual([p,prompt,n,halt],[start+j,0,1,+key.endsWith('halt')])
    assert.equal(id,runs.plain.steps.find(s=>s[0]===p)[4])
    assert.deepEqual(r.stages[i+j].slice(2,4),[-1,0])
  })
  assert.equal(post.at(-1)[0],592)
  r.tail={start,count:post.length,meanStepMs:sum(r.stages.slice(i),s=>s[6])/post.length/1e3,
    meanTargetMs:sum(r.stages.slice(i),s=>s[4])/post.length/1e3}
  if(!r.groups.length)continue
  const total=sum(r.groups,a=>a[3])
  r.breakdown=['recurrent','attention','gate + up + SwiGLU','down + residual','output'].map((name,k)=>{
    const group=r.groups.filter(a=>a[1]===k)
    assert.deepEqual(group.map(a=>a[0]),Array.from({length:16},(_,i)=>i<8?192+i:504+i))
    assert(group.every(a=>a[2]===[24,8,32,32,1][k] && a[4]===group[0][4] && a[5]===group[0][5]))
    const t=sum(group,a=>a[3])
    return {name,ms:t/16/1000,pct:100*t/total,bytes:group[0][4],q4:group[0][5]}
  })
}
for(const [k,r] of Object.entries(runs)) console.log(k,r.tail,r.breakdown?.map(x=>x.pct.toFixed(2)),r.prices)
writeFileSync(file,JSON.stringify(runs)+'\n')
