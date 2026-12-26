// node research/qwen4-scheduler/report.mjs --collect  (omit the flag for archived runs)
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {fileURLToPath} from 'node:url'

const d=fileURLToPath(new URL('.',import.meta.url))
const read=path=>readFileSync(path,'utf8').trim()
const save=(name,data)=>writeFileSync(d+name,data+'\n')
const digest=file=>createHash('sha256').update(readFileSync(file)).digest('hex')
const engines=['stock','current','scheduled']
const chats=JSON.parse(read(d+'chats.json'))
const order=['012','120','201','021','210','102']
const list=s=>s.split('\n').map(JSON.parse)
const mean=a=>sum(a)/a.length,sum=a=>a.reduce((x,y)=>x+y,0)
function quantile(values,p){
  const a=[...values].sort((x,y)=>x-y), n=(a.length-1)*p,i=Math.floor(n)
  return a[i]+(n-i)*(a[Math.ceil(n)]-a[i])
}
function collect(){
  const results=[]
  for(const [b,sequence] of order.entries()) for(const [position,idx] of Array.from(sequence).entries()){
    const engine=engines[idx], log=read('.cache/q4sched/'+b+'-'+engine+'.log')
    assert(log.endsWith(engine+' unloaded 0'))
    const dir=log.split('\n')[0],base=dir+'/'+engine
    const trace=digest(base+'.trace')
    const data=list(read(dir+'/runs.jsonl'))
    const args=JSON.parse(read(base+'.args.json')).args
    assert.equal(args[args.indexOf('-np')+1],'1')
    assert.equal(data.length,6)
    assert.equal(data[0].label,'Warmup')
    for(const [i,r] of data.slice(1).entries()){
      const index=5*b+i
      assert.equal(r.engine,engine)
      assert.equal(r.label,chats[index][0])
      assert.equal(r.cap,chats[index][1])
      assert.equal(r.cacheMiB,8192)
      assert.equal(r.context,4096)
      assert.equal(r.ubatch,512)
      assert.equal(r.timings.cache_n,0)
      assert(r.input+r.cap<r.context&&r.pressure<4&&r.tps>0&&r.ttft>0&&r.ms>r.ttft)
      if(engine==='scheduled')assert(r.scheduler.scored>0&&r.scheduler.promoted>0)
      results.push({index,block:b,position,trace,...r})
    }
  }
  save('requests.jsonl',results.map(r=>JSON.stringify(r)).join('\n'))
  return results
}
const data=process.argv.includes('--collect')?collect():list(read(d+'requests.jsonl'))
assert.equal(data.length,90)
const panel=Object.fromEntries(engines.map(e=>[e,data.filter(r=>r.engine===e).sort((a,b)=>a.index-b.index)]))
const stats=rows=>{
  assert.equal(rows.length,30)
  const metrics={first_s:r=>r.ttft/1000,decode_tps:r=>r.tps,total_s:r=>r.ms/1000,
    footprint_GiB:r=>r.peakFoot/2**30,rss_GiB:r=>r.peakRSS/2**30,disk_GiB:r=>r.diskBytes/2**30,
    load_s:r=>r.loadMs/1000,prompt_tps:r=>r.timings.prompt_per_second}
  const result={}
  for(const [key,f] of Object.entries(metrics)){
    const v=rows.map(f)
    result[key]={median:quantile(v,.5),p95:quantile(v,.95),max:Math.max(...v)}
  }
  const total=f=>sum(rows.map(f))
  result.sums={output:total(r=>r.output),input:total(r=>r.input),total_s:total(r=>r.ms/1000),
    first_s:total(r=>r.ttft/1000),disk_GiB:total(r=>r.diskBytes/2**30),pressure_events:total(r=>Number(r.pressure>1))}
  if(rows[0].engine!=='stock')Object.assign(result.sums,{
    prompt_bytes:total(r=>r.stats.batch_bytes),single_bytes:total(r=>r.stats.uploaded-r.stats.batch_bytes),
    single_misses:total(r=>r.stats.misses-r.stats.batch_misses),single_hits:total(r=>r.stats.hits-r.stats.batch_hits),
    prompt_upload_s:total(r=>r.stats.batch_us/1e6),single_upload_s:total(r=>(r.stats.upload_us-r.stats.batch_us)/1e6),
    scored:total(r=>r.scheduler?.scored??0),promoted:total(r=>r.scheduler?.promoted??0)})
  return result
}
// Each of six five-chat blocks is a unit. Enumerate all 6^6 bootstrap selections.
function paired(ratios){
  const blocks=order.map((_,i)=>mean(ratios.slice(i*5,i*5+5).map(Math.log)))
  const gains=[]
  for(let n=0;n<6**6;n++){
    let x=n, t=0
    for(let j=0;j<6;j++){t+=blocks[x%6];x=Math.floor(x/6)}
    gains.push(100*Math.expm1(t/6))
  }
  return {pct:100*Math.expm1(mean(blocks)),interval:[quantile(gains,.025),quantile(gains,.975)],wins:ratios.filter(x=>x>1).length}
}
function comparison(key,ref){
  const a=panel[key], b=panel[ref]
  const pair=f=>a.map((v,i)=>f(v,b[i]))
  for(const [i,v] of a.entries()){
    assert.equal(v.inputHash,b[i].inputHash)
    assert.equal(v.index,i)
    assert.equal(v.label,b[i].label)
  }
  return {relative_to:ref,matching_output_ids:sum(pair((x,y)=>+(x.outputHash===y.outputHash))),
    matching_text:sum(pair((x,y)=>+(x.answer===y.answer))),matching_lengths:sum(pair((x,y)=>+(x.output===y.output))),
    identical_trace_blocks:sum(pair((x,y)=>+(x.trace===y.trace)))/5,
    first_speed:paired(pair((x,y)=>y.ttft/x.ttft)),decode_speed:paired(pair((x,y)=>x.tps/y.tps)),
    request_speed:paired(pair((x,y)=>y.ms/x.ms)),
    total_saved_s:sum(pair((x,y)=>(y.ms-x.ms)/1000)),
    per_block:order.map((_,i)=>{
      const slice=f=>sum(pair(f).slice(5*i,5*i+5))
      return {block:i+1,saved_s:slice((x,y)=>(y.ms-x.ms)/1000),
        upload_saved_s:ref==='stock'?null:slice((x,y)=>(y.stats.upload_us-x.stats.upload_us)/1e6),
        speed_pct:100*Math.expm1(slice((x,y)=>Math.log(y.ms/x.ms))/5)}
    })}
}
const summary={chats:30,input_range:[Math.min(...panel.stock.map(r=>r.input)),Math.max(...panel.stock.map(r=>r.input))],
  engines:Object.fromEntries(engines.map(e=>[e,stats(panel[e])])),
  scheduled_vs_current:comparison('scheduled','current'),scheduled_vs_stock:comparison('scheduled','stock'),
  current_vs_stock:comparison('current','stock')}
save('summary.json',JSON.stringify(summary,null,2))
save('metrics.csv',['number,chat,engine,order,input,output,first_ms,decode_tps,request_ms,footprint_gib,rss_gib,disk_gib,single_misses,promoted',
  ...data.map(r=>[r.index+1,r.label,r.engine,r.position+1,r.input,r.output,r.ttft,r.tps,r.ms,r.peakFoot/2**30,r.peakRSS/2**30,r.diskBytes/2**30,
  r.stats.uploaded?r.stats.misses-r.stats.batch_misses:'',r.scheduler?.promoted??''].join(','))].join('\n'))
console.log(summary.scheduled_vs_current)
console.log(summary.scheduled_vs_stock)
