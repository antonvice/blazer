// Reconstruct the three trajectories. Equal budgets, differing text and
// early stops are distinct cases, even when the stream lengths look similar.
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
const [base,out]=process.argv.slice(2)
const read=f=>fs.readFileSync(f,'utf8').trim()
const save=(f,obj)=>fs.writeFileSync(out+'/'+f+'.json',JSON.stringify(obj,null,2)+'\n')
const sum=a=>a.reduce((x,y)=>x+y,0)
function med(a){
  assert(a.length && a.every(Number.isFinite))
  const v=a.toSorted((a,b)=>a-b)
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
const map=(keys,f)=>Object.fromEntries(keys.map(k=>[k,f(k)]))
const stock='stock-fresh-q4',early='mtp3-smart-q4',spread='mtp3-spread-q4'
const arms=[stock,early,spread], caps=[128,256,512]
const cases=read('experiments/long50.txt').split('\n').map(line=>{
  const [,cap,task,msg]=line.match(/^(\d+) (\w+) (.+)$/)
  return {cap:+cap,task,msg}
})
assert.equal(new Set(cases.map(x=>x.task)).size,50)
assert.deepEqual(caps.map(n=>cases.filter(c=>c.cap===n).length),[30,12,8])
const rows=[],inputs={},traces=[]
function inspect(r,log){
  const events=tag=>[...log.matchAll(new RegExp('\\bLAB_'+tag+' (\\[[0-9,-]+\\])','g'))].map(m=>JSON.parse(m[1]))
  const stages=events('STAGE'),prices=events('PRICE'),heads=events('HEAD'),refresh=events('REFRESH')
  const [prompt,...steps]=stages
  assert.equal(prompt[0],1)
  assert.equal(prompt[1],r.prompt_tokens)
  assert.equal(heads.length,1)
  assert(heads[0][0]===1 && heads[0][3]===0 && refresh.length<2 && log.includes('LAB_FILL early'))
  const tests=r.arm===spread?[2,5,8]:[0,1,2]
  const reference=med(tests.map(i=>steps[i][4]))
  let window=[],halted=false,spent=0,proposed=0,accepted=0,stopAt=null
  for(const [i,s] of steps.entries()){
    const [pp,n,a,d,t,,us]=s
    assert(!pp && n>=1 && n<=4 && t>0 && us>=t+d)
    if(tests.includes(i)||halted)assert(n===1 && d===0 && a===-1)
    assert(n===1?a===-1:a>=0 && a<n)
    spent+=1+Math.max(0,a)
    proposed+=n-1
    accepted+=Math.max(0,a)
    // post_decode releases the slot before observe on the terminal step.
    if(n!==4 || i===steps.length-1)continue
    window.push(s)
    if(window.length===8){
      const hits=sum(window.map(x=>x[2])),elapsed=sum(window.map(x=>x[6]))
      halted=elapsed*100>reference*(8+hits)*108
      assert.deepEqual(prices.shift(),[reference,elapsed,8,hits,+halted])
      if(halted)stopAt=spent+1
      window=[]
    }
  }
  assert(!prices.length && events('PRICE').length)
  assert.equal(proposed,r.timings.draft_n)
  assert.equal(accepted,r.timings.draft_n_accepted)
  assert.equal(spent+1,r.output_tokens)
  Object.assign(r,{reference_ms:reference/1000,stopAt,passes:steps.length,
    after:halted?r.output_tokens-stopAt:0,full:log.includes('drafting with the full head'),
    draft_ms:sum(steps.map(x=>x[3]))/1000,target_ms:sum(steps.map(x=>x[4]))/1000})
  traces.push({task:r.task,arm:r.arm,heads,refresh,prices:events('PRICE'),stages})
}
let begin=0
while(begin<cases.length){
  const cap=cases[begin].cap
  let end=begin+1
  while(end<cases.length && cases[end].cap===cap)end++
  const dir=base+'/set'+(begin+1)+'/'
  const rendered=JSON.parse(read(dir+'prompts.json'))
  const block=read(dir+'requests.jsonl').split('\n').map(JSON.parse)
  assert.equal(block.length,(end-begin)*3)
  assert.deepEqual(Object.keys(rendered),cases.slice(begin,end).map(c=>c.task))
  for(const [i,{task,msg}] of cases.slice(begin,end).entries()){
    assert(rendered[task].prompt.includes(msg))
    const order=arms.slice(i%3).concat(arms.slice(0,i%3))
    if(i%2)order.reverse()
    const group=block.slice(i*3,i*3+3)
    assert.deepEqual(group.map(r=>r.arm),order)
    for(const [j,r] of group.entries()){
      assert(r.task===task && r.input==='ids' && r.round===1 && r.prompt_length_match)
      assert(r.prompt_tokens===rendered[task].tokens.length && r.timings.cache_n===0)
      assert(r.output_tokens<=cap && (r.output_tokens===cap || r.finish==='stop'))
      assert.equal(createHash('sha256').update(r.text).digest('hex'),r.sha256)
      assert(r.text && r.ms>r.ttft_ms && r.ttft_ms>0)
      assert(Math.abs(r.decode_tps-1000*(r.output_tokens-1)/(r.ms-r.ttft_ms))<1e-7)
      Object.assign(r,{cap,order:j+1})
    }
  }
  for(const a of [early,spread]){
    const chunks=read(dir+a+'.log').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).slice(2)
    assert.equal(chunks.length,end-begin)
    block.filter(r=>r.arm===a).forEach((r,i)=>inspect(r,chunks[i]))
  }
  Object.assign(inputs,rendered)
  rows.push(...block)
  begin=end
}
const totals=map(arms,arm=>{
  const all=rows.filter(r=>r.arm===arm)
  const stops=all.filter(r=>r.stopAt)
  return {requests:all.length,total_ms:sum(all.map(r=>r.ms)),ttft_ms:med(all.map(r=>r.ttft_ms)),
    tokens:sum(all.map(r=>r.output_tokens)),pooled:1000*sum(all.map(r=>r.output_tokens-1))/sum(all.map(r=>r.ms-r.ttft_ms)),
    ...(arm===stock?{}:{stops:stops.length,stopAt:stops.length?med(stops.map(r=>r.stopAt)):null,
      full:all.filter(r=>r.full).length,passes:sum(all.map(r=>r.passes)),after:sum(all.map(r=>r.after)),
      drafts:sum(all.map(r=>r.timings.draft_n)),accepted:sum(all.map(r=>r.timings.draft_n_accepted)),
      reference_ms:med(all.map(r=>r.reference_ms)),draft_ms:sum(all.map(r=>r.draft_ms)),target_ms:sum(all.map(r=>r.target_ms))})}
})
const metrics=['first','decode','saved']
function describe(group){
  if(!group.length)return null
  return {n:group.length,matches:group.filter(r=>r.exact).length,both:group.filter(r=>r.first>0&&r.decode>0).length,
    ...map(metrics,k=>({median:med(group.map(r=>r[k])),wins:group.filter(r=>r[k]>0).length}))}
}
function compare(a,b){
  const pairs=rows.filter(r=>r.arm===a).map(r=>{
    const ref=rows.find(s=>s.arm===b && r.task===s.task)
    return {task:r.task,lang:r.task.split('_')[0],cap:r.cap,exact:r.sha256===ref.sha256,
      capped:r.output_tokens===r.cap && ref.output_tokens===r.cap,ranFirst:r.order<ref.order,
      first:100*(1-r.ttft_ms/ref.ttft_ms),decode:100*(r.decode_tps/ref.decode_tps-1),saved:100*(1-r.ms/ref.ms)}
  })
  const full=pairs.filter(r=>r.capped)
  const languages=[...new Set(pairs.map(r=>r.lang))]
  assert(languages.length===10 && languages.every(l=>pairs.filter(r=>r.lang===l).length===5))
  const clusters=languages.map(l=>full.filter(r=>r.lang===l))
  const dist=map(metrics,()=>[])
  let seed=17
  for(let i=0;i<10000;i++){
    const sample=[]
    for(let j=0;j<clusters.length;j++){
      seed=(Math.imul(1664525,seed)+1013904223)>>>0
      sample.push(...clusters[Math.floor(seed*clusters.length/4294967296)])
    }
    for(const k of metrics)dist[k].push(med(sample.map(r=>r[k])))
  }
  const intervals=map(metrics,k=>{
    const d=dist[k].sort((a,b)=>a-b)
    return [d[249],d[9749]]
  })
  return {a,b,all:describe(full),intervals,exact:describe(full.filter(p=>p.exact)),
    budget:map(caps,k=>describe(full.filter(p=>p.cap===k))),
    order:[true,false].map(v=>describe(full.filter(p=>p.ranFirst===v))),pairs}
}
const comparisons=[compare(spread,stock),compare(spread,early),compare(early,stock)]
console.log(totals)
for(const {a,b,all,intervals} of comparisons)console.log(a,b,all,intervals)
save('inputs',inputs)
save('stages',traces)
save('summary',{totals,comparisons})
fs.writeFileSync(out+'/requests.jsonl',rows.map(r=>JSON.stringify(r)).join('\n')+'\n')
