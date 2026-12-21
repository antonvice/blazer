import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {median,interval} from '../../experiments/step_stats.mjs'
const file=f=>new URL(f,import.meta.url),read=f=>readFileSync(file(f),'utf8')
const rows=f=>read(f+'.jsonl').trim().split('\n').map(JSON.parse)
const chats=rows('chats'),arms=['mirai','mlx2','mojo2','mlx4','mojo4']
const groups=Object.values(Object.groupBy(chats,t=>t.index)),stats={workers:{},pairs:{},checks:{}}
const med=(a,k)=>median(a.map(t=>t[k]))
assert.equal(chats.length,50)
const position=new Set()
for(let i=0;i<25;i++){
  const [r,s]=chats.slice(i*2,i*2+2)
  assert(r.begin===s.begin&&r.end===s.end&&r.arm===s.arm&&r.pid===s.pid&&r.begin<r.end)
  assert.equal(r.block,Math.floor(i/5))
  if(i)assert(chats[i*2-1].end<=r.begin)
  position.add(r.arm+i%5)
}
assert.equal(position.size,25)
assert.equal(groups.length,10)
for(const g of groups){
  assert.equal(g.length,5)
  assert.equal(new Set(g.map(r=>r.arm)).size,5)
  assert.equal(new Set(g.map(r=>r.ids)).size,1)
  assert(g.every(t=>t.power===1&&t.n===64&&t.tokens.length===t.n&&t.first>0&&t.ms>t.first))
}
for(const arm of arms){
  const g=chats.filter(r=>r.arm===arm)
  stats.workers[arm]={ms:med(g,'ms'),first:med(g,'first'),rate:med(g,'rate')}
}
const gain=a=>({median:median(a),ci:interval(a.map(saved=>({saved}))),wins:a.filter(v=>v>0).length})
for(const [x,y] of [['mlx2','mlx4'],['mojo2','mojo4'],['mojo2','mlx2'],['mojo4','mlx4'],['mojo2','mirai'],['mojo4','mirai'],['mlx2','mirai']]){
  const pairs=groups.map(g=>[x,y].map(k=>g.find(t=>t.arm===k)))
  const prefixes=pairs.map(([a,b])=>{let n=0;while(n<a.n&&a.tokens[n]===b.tokens[n])n++;return n})
  const total=k=>pairs.reduce((n,[a,b])=>n+a[k]-b[k],0)
  stats.pairs[x+'_'+y]={totalGapMs:total('ms'),totalFirstMs:total('first'),
    firstWins:pairs.filter(([a,b])=>a.first<b.first).length,saved:gain(pairs.map(([a,b])=>100*(1-a.ms/b.ms))),
    rate:gain(pairs.map(([a,b])=>100*(a.rate/b.rate-1))),
    first:prefixes.filter(t=>t>0).length,exact:prefixes.filter(t=>t===64).length,
    medianPrefix:median(prefixes),prefixes}
}
const answers=JSON.parse(read('../v0.01/answers.json'))
for(const bits of [2,4]){
  const tests=rows('test'+bits)
  assert.equal(tests.length,answers.length)
  stats.checks[bits]={correct:tests.filter((t,i)=>t.text.trim()===answers[i].expected).length,
    same:tests.filter((t,i)=>t.text===answers[i].responses['mlx'+bits]).length}
}
if(process.argv[2]!=='chats'){
  const kernels=rows('kernels').concat(rows('repeats'))
  assert.equal(kernels.length,1080)
  stats.projections={}
  for(const bits of [2,4]){
    const v=rows('verify'+bits)
    assert.equal(v.length,13)
    const logits=v.filter(t=>t.role==='logits')
    assert.equal(logits.length,10)
    stats.checks[bits].cosine=med(logits,'cosine')
    assert.equal(logits.filter(t=>t.same).length,stats.pairs['mojo'+bits+'_mlx'+bits].first)
    for(const role of ['head','gate','down']){
      const g=kernels.filter(t=>t.bits===bits&&t.role===role)
      const out={check:v.find(t=>t.role===role)}
      for(const arm of ['mlx','mojo']){
        const a=g.filter(t=>t.engine===arm)
        assert.equal(a.length,90)
        const runs=Array.from({length:6},(_,i)=>{
          const pass=a.slice(i*15,i*15+15)
          assert(pass.every((r,j)=>r.repeat===j&&r.ms>0))
          return med(pass,'ms')
        })
        out[arm]=median(runs)
        out[arm+'Runs']=runs
      }
      out.mlxWins=out.mlxRuns.filter((x,i)=>x<out.mojoRuns[i]).length
      stats.projections[role+bits]=out
    }
  }
  writeFileSync(file('stats.json'),JSON.stringify(stats,null,2)+'\n')
}
console.table(stats.workers)
for(const [k,v] of Object.entries(stats.pairs))console.log(k,...[v.saved,v.rate].map(t=>[t.median,...t.ci].map(v=>v.toFixed(2)).join('/')+' wins='+t.wins),v.first,v.exact,v.medianPrefix)
console.log(stats.checks)
for(const [k,v] of Object.entries(stats.projections??{}))console.log(k,v.mlxWins,[v.mlx,v.mojo,...v.mlxRuns,...v.mojoRuns].map(t=>t.toFixed(3)).join(' '),v.check.relative_l2)
