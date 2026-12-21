import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,interval} from '../../experiments/step_stats.mjs'
const path=f=>process.argv[2]?process.argv[2]+'/'+f:new URL(f,import.meta.url)
const rows=f=>readFileSync(path(f+'.jsonl'),'utf8').trim().split('\n').map(JSON.parse)
const med=(a,k)=>median(a.map(t=>t[k]))
const round=x=>Math.round(x*100)/100
const all=rows('chats'),stats={}
assert.equal(all.length,144)
for(let i=0;i<all.length;i+=8){
  const block=all.slice(i,i+8)
  assert(block.every(r=>r.pid===block[0].pid&&r.begin===block[0].begin&&r.end===block[0].end&&r.end>r.begin))
  if(i)assert(all[i-1].end<=block[0].begin)
}
for(const bits of [4,2]){
  const run=all.filter(t=>t.bits===bits), chats=run.filter(t=>t.index!=null)
  const data=stats[bits]={power:[...new Set(run.map(t=>t.power))],workers:{},paired:{},kernels:{},saved:{}}
  const groups=Object.values(Object.groupBy(run,t=>t.index??'check'+t.test))
  assert.equal(groups.length,24)
  for(const g of groups){
    assert.equal(new Set(g.map(t=>t.arm)).size,3)
    assert.equal(new Set(g.map(t=>t.ids)).size,1)
    assert(g.every(t=>t.first>0&&t.ms>=t.first))
  }
  for(const arm of ['gemv','tiled','mlx']){
    const c=chats.filter(t=>t.arm===arm)
    assert.equal(c.length,12)
    assert(c.every(t=>t.tokens.length===32))
    data.workers[arm]={first:med(c,'first'),ms:med(c,'ms'),decode:median(c.map(t=>31000/(t.ms-t.first))),
      correct:run.filter(t=>t.arm===arm&&t.correct).length}
    if(arm==='tiled')continue
    const pair=c.map(t=>[chats.find(u=>u.arm==='tiled'&&u.index===t.index),t])
    function comparison(key){
      const saved=pair.map(([x,y])=>100*(1-x[key]/y[key]))
      return {wins:saved.filter(p=>p>0).length,saved:median(saved),interval:interval(saved.map(saved=>({saved})))}
    }
    data.paired[arm]={first:comparison('first'),ms:comparison('ms'),
      sameFirst:pair.filter(([x,y])=>x.tokens[0]===y.tokens[0]).length,
      sameReply:pair.filter(([x,y])=>x.text===y.text).length}
  }
  for(const [pass,count] of Object.entries({screen:40,native:44,tune:56,policy:68})){
    const sweep=rows(pass+bits)
    assert.equal(sweep.length,count)
    const table=data.kernels[pass]={}
    for(const [m,group] of Object.entries(Object.groupBy(sweep,r=>r.m))){
      assert.equal(new Set(group.map(t=>t.role)).size,4)
      const times=table[m]={}
      for(const arm of Object.keys(group[0].us)){
        for(const t of group){
          assert.equal(t.bits,bits)
          assert.equal(t.us[arm].length,pass==='screen'?14:16)
          assert(t.check[arm].rel<0.01)
          if((m>=15||pass==='policy')&&!['a','exact'].includes(arm))assert.equal(t.check[arm].same,t.m*t.n)
        }
        times[arm]=group.reduce((n,t)=>n+median(t.us[arm])/1000,0)
      }
      if(pass==='policy')data.saved[m]=100*(1-times.auto/times.mlx)
    }
  }
  console.log(bits,JSON.stringify(data.workers,(_,x)=>typeof x==='number'?round(x):x),
    JSON.stringify(data.paired,(_,x)=>typeof x==='number'?round(x):x))
}
writeFileSync(path('stats.json'),JSON.stringify(stats,(_,x)=>typeof x==='number'?round(x):x,2)+'\n')
