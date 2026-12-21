import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const [lib,d,id,rounds]=process.argv.slice(2)
const variants=JSON.parse(readFileSync(lib+'/variants.json'))
const winner=Number(id),bytes=849346560
const lines=file=>readFileSync(d+'/'+file,'utf8').trim().split('\n')
const median=a=>{
  const x=a.toSorted((a,b)=>a-b)
  return (x[Math.floor(x.length/2)]+x[Math.floor((x.length-1)/2)])/2
}
function run(label,slots,n){
  const trials=lines(label+'.jsonl').map(line=>JSON.parse(line))
  const checks=trials.filter(x=>x.bytes)
  assert.equal(trials.length,slots.length*(n+1))
  assert.deepEqual(checks.map(x=>x.slot),slots)
  assert(checks.every(x=>x.bytes===bytes&&x.max_layer_relative_l2<1e-4))
  const times=slots.map(slot=>{
    const t=trials.filter(x=>x.slot===slot&&x.ms>0)
    assert.deepEqual(t.map(x=>x.round),Array.from({length:n},(_,i)=>i))
    return t.map(x=>x.ms)
  })
  const summary=slots.map((slot,i)=>{
    const ms=median(times[i])
    return {slot,name:variants[slot]?.name??'Metal',ms,gbps:bytes/ms/1e6,
      saved:median(times[i].map((t,j)=>100*(1-t/times[0][j]))),
      wins:times[i].filter((t,j)=>t<times[0][j]).length}
  })
  console.table(summary)
  return {checks,times,summary}
}
const screen=run('screen',[-1,...variants.keys()],Number(rounds))
assert.equal(winner,screen.summary.slice(1).sort((a,b)=>a.ms-b.ms)[0].slot)
const pair=run('pair',[-1,winner],48)
const readMs=[1,2].map(i=>{
  const rows=lines('read'+i+'.txt').map(x=>x.split(/\s+/).map(Number))
  assert.equal(rows.length,27)
  return rows.map(([j,b,ns],k)=>{assert(j===k&&b===bytes&&ns>0);return ns/1e6})
})
const readGbps=bytes/median(readMs.flat())/1e6
console.log('Read GB/s',readGbps)
writeFileSync(d+'/micro.json',JSON.stringify({variants,bytes,winner,screen,pair,readMs,readGbps},null,2)+'\n')
