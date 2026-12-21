// Select once on explain/edit. Use extract/config only for confirmation.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const [d,out,phase]=process.argv.slice(2)
const first=phase==='select'
const prior=first?null:JSON.parse(readFileSync(out+'/screen.json'))
const names=['down q4','down q6','output + residual','input + conv','gate + controls','delta','gate + up']
const expected={'attention':8,'delta':24,'down q4':16,'down q6':16,'gate + controls':24,'gate + up':32,
  head:1,'input + conv':24,'output + residual':24}
const median=a=>{
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
const save=(file,data)=>writeFileSync(out+'/'+file+'.json',JSON.stringify(data)+'\n')
const load=(task,name)=>readFileSync(d+'/'+task+'/'+name+'.jsonl','utf8').trim().split('\n').map(s=>JSON.parse(s))
const choices=first?['0000000','1111111','2222220']:['0000000',prior.choice]
const tasks=first?['explain','edit']:['extract','config']
const rows=tasks.flatMap(t=>load(t,first?'screen':'confirmation')).filter(r=>r.i>2)
assert.equal(rows.length,72*choices.length)
for(const r of rows)assert.deepEqual(r.calls,expected)
const pairs=tasks.flatMap(task=>Array.from({length:36},(_,k)=>{
  const p=rows.filter(r=>r.task===task&&r.i===k+3)
  assert.equal(new Set(p.map(r=>r.token)).size,1)
  assert.equal(p.length,choices.length)
  return choices.map(c=>p.find(r=>r.choice===c))
}))
function stats(name,idx){
  const data=pairs.map(p=>100*(1-p[idx].groups[name]/p[0].groups[name]))
  return {saved:median(data),wins:data.filter(x=>x>0).length,byTask:[median(data.slice(0,36)),median(data.slice(36))],
    ms:median(pairs.map(p=>p[idx].groups[name])),control:median(pairs.map(p=>p[0].groups[name]))}
}
const groups=names.map((name,i)=>{
  const trials=[stats(name,1)]
  if(first&&i<6)trials.push(stats(name,2))
  const tile=first?(trials[1]?.saved>trials[0].saved?2:1):Number(prior.choice[i])
  const best=trials[first?tile-1:0]
  return {name,tile,trials,best}
})
const choice=groups.map(r=>r.tile).join('')
console.table(groups.map(({name,tile,best:t})=>({name,tile,pct:t.saved,wins:t.wins,a:t.byTask[0],b:t.byTask[1]})))
if(first){
  const steps=['explain','edit','extract','config'].flatMap(t=>load(t,'profile').filter(r=>r.i>0))
  assert.equal(steps.length,64)
  for(const r of steps)assert.deepEqual(r.calls,expected)
  const sum=steps.reduce((s,r)=>s+Object.values(r.groups).reduce((x,y)=>x+y,0),0)
  const profile=Object.entries(expected).map(([name,calls])=>{
    const time=steps.reduce((s,r)=>s+r.groups[name],0)
    return {name,calls,ms:time/64,pct:100*time/sum,bytes:steps[0].bytes[name]}
  })
  save('profile',{profile,steps,ordinary:['explain','edit','extract','config'].flatMap(t=>load(t,'save'))})
  save('screen',{choice,groups,rows})
}else{
  const winner=groups.map((r,i)=>prior.groups[i].best.saved>0 && r.best.saved>0 && r.best.wins>36?r.tile:0).join('')
  console.log({choice,winner})
  save('confirmation',{choice,winner,groups,rows})
}
