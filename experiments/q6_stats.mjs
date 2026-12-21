// Summarize the isolated projection and matched-precision runs separately.
import assert from 'node:assert/strict'
import fs from 'node:fs'
import {createHash} from 'node:crypto'
const [base,out]=process.argv.slice(2)
const read=p=>fs.readFileSync(base+'/'+p,'utf8').trim()
const save=(f,v)=>fs.writeFileSync(out+'/'+f,JSON.stringify(v,null,2)+'\n')
const median=a=>{
  assert(a.length && a.every(Number.isFinite))
  const v=a.toSorted((x,y)=>x-y)
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
const modes=['stock2','pair4','pair2','tiled','four','narrow','compact','stock1','single','first']
const ref=k=>modes.indexOf(k)<7?'stock2':'stock1'
function collect(i,order,rounds){
  const log=read('screen/'+i+'.log')
  assert(log.includes('kernel_mul_mv_mma_q6_K_f32_nt4_rt1') && !log.includes('LAB_AIR unavailable'))
  const checks=[...log.matchAll(/^Q6_CHECK (\w+) (\d+) (\S+) (\S+) (\d+) (\d+)$/gm)].map(
    ([,mode,row,peak,l2,expected,actual])=>({mode,row:+row,peak:+peak,l2:+l2,expected:+expected,actual:+actual}))
  assert(checks.every(c=>c.expected===c.actual && c.l2<1e-5 && c.peak<1e-3))
  const times=Array.from({length:rounds},()=>({}))
  for(const line of read('screen/'+i+'.txt').split('\n')){
    const [r,k,v]=line.split(' ')
    assert(order.includes(k) && +v>0 && !(k in times[r]))
    times[r][k]=+v
  }
  for(const k of order){
    assert.deepEqual(checks.filter(c=>c.mode===k).map(c=>c.row),ref(k)==='stock2'?[0,1]:[0])
    if(!k.startsWith('stock')) assert(log.includes('LAB_Q6 '+k+' '))
    for(let j=0;j<order.length;j++)assert.equal(times.filter(t=>Object.keys(t)[j]===k).length,rounds/order.length)
  }
  return {checks,times}
}
const runs=[1,2,3,4].map(i=>collect(i,modes,30))
const kernel={}
for(const mode of modes){
  const paired=runs.map(({times})=>median(times.map(t=>100*(t[mode]/t[ref(mode)]-1))))
  const peak=Math.max(...runs.flatMap(r=>r.checks.filter(c=>c.mode===mode).map(c=>c.peak)))
  const ms=median(runs.map(({times})=>median(times.map(v=>v[mode]))))
  kernel[mode]={ms,peak,pct:median(paired),paired,wins:paired.filter(x=>x<0).length}
  console.log(mode,ms.toFixed(3),median(paired).toFixed(2)+'%',kernel[mode].wins)
}
save('kernel.json',{kernel,runs,capture:JSON.parse(read('screen/capture.json'))})
const trials=['edit','extract','config','config','extract','edit'].map((task,i)=>{
  const capture=JSON.parse(read('screen/'+task+'/capture.json'))
  assert.equal(capture.task,task)
  const {checks,times}=collect('c'+(i+1),['stock2','four'],40)
  for(const [j,t] of times.entries())assert.equal(Object.keys(t)[j%2],'stock2')
  for(const c of checks)assert.equal(c.expected,c.row?capture.next_token:capture.second_token)
  const changes=times.map(t=>100*(t.four/t.stock2-1))
  return {capture,checks,times,stock:median(times.map(t=>t.stock2)),mojo:median(times.map(t=>t.four)),
    pct:median(changes),wins:changes.filter(x=>x<0).length}
})
const confirmation={stock:median(trials.map(t=>t.stock)),mojo:median(trials.map(t=>t.mojo)),
  pct:median(trials.map(t=>t.pct)),wins:trials.filter(t=>t.pct<0).length}
console.log('Independent confirmation',confirmation)
save('confirm.json',{...confirmation,trials})
const prompts=JSON.parse(read('bf/prompts.json'))
const rows=[]
const maxLogs={}
const armNames=['stock-bf16','max-bf16','native-bf16']
for(const block of ['bf','reverse']){
  const info=read(block+'/max-bf16.log')
  assert(info.includes('OverlapTextGenerationPipeline') && info.includes('gpu[0]') && info.includes('DType.bfloat16'))
  maxLogs[block]=info.split('\n').filter(l=>/overlap scheduling|pipeline +: OverlapTextGenerationPipeline|devices +: gpu\[0\]|cache_dtype +: DType.bfloat16/.test(l))
  assert.deepEqual(prompts,JSON.parse(read(block+'/prompts.json')))
  const order=block==='bf'?armNames:armNames.toReversed()
  for(const arm of order){
    const data=read(block+'/'+arm+'.jsonl').split('\n').map(JSON.parse)
    assert(data.every(r=>r.arm===arm))
    assert.deepEqual(data.map(x=>[x.round,x.task]),[1,2].flatMap(r=>Object.keys(prompts).map((_,i)=>[r,Object.keys(prompts)[(i+r-1)%4]])))
    rows.push(...data.map(r=>({...r,block})))
  }
}
for(const r of rows){
  assert(r.prompt_tokens===prompts[r.task].tokens.length && r.prompt_length_match)
  assert(r.output_tokens===24 && r.finish==='length' && r.ms>r.ttft_ms && r.ttft_ms>0)
  assert(Math.abs(r.decode_tps-23000/(r.ms-r.ttft_ms))<1e-7)
  assert.equal(createHash('sha256').update(r.text).digest('hex'),r.sha256)
  if(r.arm==='max-bf16')assert(r.prompt_ids_match && r.ids.length===24)
  else assert.equal(r.timings.cache_n,0)
}
function compare(list,refArm='stock-bf16'){
  const reference=list.filter(r=>r.arm===refArm)
  const arms={}
  for(const arm of armNames){
    const data=list.filter(r=>r.arm===arm)
    const key=r=>[r.block,r.task,r.round]
    assert.deepEqual(data.map(key),reference.map(key))
    const changes=data.map((v,i)=>100*(v.ms/reference[i].ms-1))
    const first=data.map((v,i)=>100*(v.ttft_ms/reference[i].ttft_ms-1))
    arms[arm]={ttft_ms:median(data.map(r=>r.ttft_ms)),ms:median(data.map(r=>r.ms)),decode_tps:median(data.map(r=>r.decode_tps)),
      pct:median(changes),wins:changes.filter(x=>x<0).length,matches:data.filter((r,i)=>r.text===reference[i].text).length,
      first_pct:median(first),first_wins:first.filter(x=>x<0).length}
  }
  return arms
}
const arms=compare(rows)
assert.deepEqual(prompts,JSON.parse(fs.readFileSync(out+'/inputs.json')).chat)
save('bf16.json',{arms,forward:compare(rows.slice(0,24)),reverse:compare(rows.slice(24)),
  nativeVsMax:compare(rows,'max-bf16')['native-bf16'],prompts,maxLogs,rows})
console.table(arms)
