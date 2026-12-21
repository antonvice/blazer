import fs from 'node:fs'
import assert from 'node:assert/strict'
const [base,out,pass]=process.argv.slice(2)
const mma=process.argv[5]==='mma'
const report=out+(mma?'/mma.json':'/operators.json')
const read=f=>fs.readFileSync(base+'/'+f,'utf8').trim()
function med(a){
  assert(a.length && a.every(Number.isFinite))
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
const summary={}
for(const op of mma?['head']:['head','ffn']){
  const head=op==='head'
  const all=mma?['narrow2','mma1','mma2','mma4']:
    head?['head1','head2','head4','narrow2','scale2','scale4']:['ffn1','ffn2']
  const bytes=head?248320*210*10:9216*144*10*2
  const result=summary[op]={bytes}
  function measure(tasks,kernels,rounds){
    const modes=['stock',...kernels]
    const captures=tasks.map(task=>{
      const dir=task+'-'+op+'/'
      const meta=JSON.parse(read(dir+'capture.json'))
      assert(meta.task===task && meta.steps===4)
      const log=read(dir+'checks')
      assert(!log.includes('LAB_AIR unavailable'))
      const dispatches=[...log.matchAll(/^LAB_V4 (\w+)/gm)].map(m=>m[1])
      assert.deepEqual(dispatches.sort(),[...kernels].sort())
      if(!head)assert(log.includes('V4_FALLBACK') && !log.split('V4_FALLBACK')[1].includes('LAB_V4'))
      const checks=log.split('\n').filter(l=>l.startsWith('V4_CHECK ')).map(l=>{
        const [,kernel,t,peak,rel,a,b]=l.split(' ')
        assert(+peak<(head?0.001:0.0001) && +rel<1e-5 && (!head||a===b))
        return {kernel,t:+t,peak:+peak,relative_l2:+rel,argmax:[+a,+b]}
      })
      for(const m of modes)assert.deepEqual(checks.filter(c=>c.kernel===m).map(c=>c.t),[0,1,2,3])
      const times=Array.from({length:rounds},()=>({}))
      for(const l of read(dir+'times').split('\n')){
        const [r,k,ms]=l.split(' ')
        assert(+ms>0 && modes.includes(k) && !Object.hasOwn(times[r],k))
        times[r][k]=+ms
      }
      for(const r of times)assert.equal(Object.keys(r).length,modes.length)
      for(const m of modes)for(let i=0;i<modes.length;i++)
        assert.equal(times.filter(t=>Object.keys(t)[i]===m).length,rounds/modes.length)
      return {task,meta,checks,dispatches,times}
    })
    const all=captures.flatMap(x=>x.times)
    const stats=Object.fromEntries(modes.map(m=>{
      const ms=med(all.map(t=>t[m]))
      return [m,{ms,logicalGBps:bytes/ms/1e6,wins:all.filter(t=>t[m]<t.stock).length,
        change:med(all.map(t=>100*(t[m]/t.stock-1)))}]
    }))
    return {captures,stats}
  }
  const screen=result.screen=measure(['explain','edit'],all,mma?40:42)
  const candidates=mma?all.slice(1):all
  const selected=result.selected=candidates.toSorted((a,b)=>screen.stats[a].change-screen.stats[b].change)[0]
  if(pass==='confirm'){
    assert.equal(JSON.parse(fs.readFileSync(report))[op].selected,selected)
    result.confirm=measure(['extract','config'],[selected],28)
  }
  console.log(op,selected,screen.stats[selected].change,result.confirm?.stats[selected].change)
}
fs.writeFileSync(report,JSON.stringify(summary,null,2)+'\n')
