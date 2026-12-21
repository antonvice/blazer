// No import-time worker. One process owns the model until we have observed its exit.
import {spawn,execFileSync} from 'node:child_process'
import {createServer} from 'node:http'
import {once} from 'node:events'
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {createHash} from 'node:crypto'
import {loadavg} from 'node:os'
import {resolve} from 'node:path'
import {setTimeout as sleep} from 'node:timers/promises'
import assert from 'node:assert/strict'

const dir=process.argv[2],base=resolve('.cache/uzu')
const read=f=>readFileSync(f,'utf8'),sha=t=>createHash('sha256').update(t).digest('hex')
const record=(k,r)=>appendFileSync(dir+'/'+k+'.jsonl',JSON.stringify(r)+'\n')
const {list,sha256}=JSON.parse(read(dir+'/sources.json'))
const config=JSON.parse(read(dir+'/config.json'))
const {suite}=config,layered=['early','pulse','lanes'].includes(suite)
const prefill=layered||suite==='prompt',decode=suite==='decode',ffn=suite==='ffn'||decode||prefill
const d=base+'/'+(layered||ffn?suite:'packed')
const data=read(d+'/'+sha256+'.json')
assert.equal(sha(data),sha256)
const prompts=JSON.parse(data)
const rows=existsSync(dir+'/chats.jsonl')?read(dir+'/chats.jsonl').trim().split('\n').filter(Boolean).map(JSON.parse):[]
const now=()=>new Date().toISOString()
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_')))
async function run(arm,block,items){
  const stock=arm==='uzu',lab=arm==='lab'
  const options=prefill?{
    LAB_PACKED_PREFILL:'1',LAB_FFN:'7',LAB_ROW_REUSE:'15',
    ...(lab||layered)&&{LAB_LAYERED:'1'},
    ...suite==='early'&&lab&&{LAB_SUBMIT_AFTER:'1'},
    ...suite==='pulse'&&lab&&{LAB_FAST_DECODE:'1'},
    ...suite==='lanes'&&(lab?{LAB_STATE:d+'/packed.metallib',LAB_SCAN:'1'}:{LAB_STATE:d+'/old/packed.metallib'})
  }:
    decode?{LAB_PACKED_PREFILL:'1',LAB_FFN:'7',...lab&&{LAB_ROW_REUSE:String(config.lab.reuse)}}:
    ffn?{LAB_PACKED_PREFILL:'1',...lab&&{LAB_FFN:String(config.lab.plan)},LAB_STATE:d+(lab?'/fused.metallib':'/old/air/packed.metallib')}:
    lab?{LAB_PACKED_PREFILL:'1',LAB_STATE:d+'/rot.metallib'}:
    {LAB_KV8:'1',LAB_UNPACK:'1',LAB_QTIP:'1',LAB_STATE:d+'/old/air/state.metallib'}
  const start=performance.now(),begin=now()
  const child=stock?spawn(base+'/0.7.5/mirai-aarch64-apple-darwin',
    ['server','--model',base+'/split','--host','127.0.0.1','--port','18991','--no-prefix-cache','--seed','123'],{env,cwd:base}):
    spawn(d+(lab?'/next':'/old/qwen-s'),[],{env:{...env,...options}})
  const session={arm,block,pid:child.pid,begin}
  const done=once(child,'exit')
  const memory=()=>JSON.parse(execFileSync(d+'/memory',[String(child.pid)]))
  let logs='',server
  const collect=c=>{logs+=c}
  child.stderr.on('data',collect)
  if(stock)child.stdout.on('data',collect)
  else{
    const reader=createInterface({input:child.stdout})[Symbol.asyncIterator]()
    server=createServer(async(req,res)=>{
      try{
        let body=''
        for await(const c of req)body+=c
        const {max_tokens,messages}=JSON.parse(body)
        child.stdin.write(JSON.stringify({user:messages[0].content,limit:max_tokens,...config[arm]})+'\n')
        const result=await reader.next()
        assert(!result.done,'worker exited')
        const r=JSON.parse(result.value)
        assert(!r.error,r.error)
        res.end(JSON.stringify({choices:[{message:{content:r.text}}],usage:{prompt_tokens:r.prompt_tokens,completion_tokens:r.tokens.length},
          ids:sha(JSON.stringify(r.ids)),tokens:sha(JSON.stringify(r.tokens)),ttft:r.ttft_ms,gpu:r.gpu_ms,worker:ffn?r.ms:undefined,submission:r.submission}))
      }catch(e){res.writeHead(500);res.end(String(e))}
    })
  }
  async function request(index,cap){
    const content=index==null?'Why is the sky blue?':prompts[index]
    assert(content)
    const body=JSON.stringify({model:arm,messages:[{role:'user',content}],max_tokens:cap,temperature:0,enable_thinking:false})
    const port=stock?18991:server.address().port
    const t=performance.now()
    const res=await fetch('http://127.0.0.1:'+port+'/v1/chat/completions',
      {method:'POST',body,headers:{'content-type':'application/json'},signal:AbortSignal.timeout(300000)})
    const raw=await res.text(),ms=performance.now()-t
    assert(res.ok,raw.slice(0,120))
    const r=JSON.parse(raw),answer=r.choices[0].message.content??''
    let ttft=r.ttft
    if(stock){
      const key='['+r.id.slice(0,8)+'] completed'
      for(let i=0;i<100&&!logs.includes(key);i++)await sleep(10)
      const line=logs.split('\n').find(l=>l.includes(key))
      assert(line?.includes('(0 cached'),line)
      ttft=1000*Number(line.match(/ttft ([0-9.]+)s/)[1])
    }
    const n=r.usage.completion_tokens,input=r.usage.prompt_tokens
    if(suite==='early'&&lab){
      const {after,steps,gap_ms,fast_projections}=r.submission
      assert(after===1&&steps===n-(n===cap?1:0)&&Number.isFinite(gap_ms)&&fast_projections===false)
    }
    assert(n>=1&&n<=cap&&input>0&&ttft>0&&(n===1||ttft<ms))
    return {index,arm,block,cap,input,n,ms,ttft,tps:n>1?1000*(n-1)/(ms-ttft):null,gpu:r.gpu,worker:r.worker,ids:r.ids,tokens:r.tokens,
      sha:sha(answer),trim:sha(answer.trimEnd()),submission:r.submission,load:loadavg()[0],end:now()}
  }
  try{
    if(server){server.listen(0,'127.0.0.1');await once(server,'listening')}
    const marker=stock?'Available at:':'Ready in '
    for(let i=0;!logs.includes(marker);i++){
      assert(child.exitCode===null&&i<6000,logs.slice(-300))
      await sleep(20)
    }
    session.ready=performance.now()-start
    session.metal=stock?null:Number(logs.match(/([\d.]+) GB allocated/)[1])
    const warm=await request(null,8)
    session.launch=performance.now()-start
    session.warm=warm.ms
    session.memory=memory()
    for(const {index,cap} of items){
      if(rows.some(r=>r.index===index&&r.arm===arm))continue
      const row={...await request(index,cap),...memory()}
      record('chats',row)
      rows.push(row)
      console.error(block,arm,index,row.input,row.n,row.ttft.toFixed(),row.tps?.toFixed(1))
    }
    for(const {index} of items)record('one',await request(index,1))
    session.ok=true
  }finally{
    server?.close()
    if(child.exitCode===null){if(stock)child.kill();else child.stdin.end()}
    const [exit,signal]=await done
    appendFileSync(dir+'/server.log',logs+'\n')
    record('sessions',{...session,exit,signal,end:now()})
    assert(stock?signal==='SIGTERM'||exit===0:exit===0,logs.slice(-300))
  }
}
let long=0
for(const items of Object.values(Object.groupBy(list,r=>r.block))){
  const {order,block,spare}=items[0]
  if(spare&&long>=30)break
  for(const arm of order){
    if(items.every(t=>rows.some(r=>r.arm===arm&&r.index===t.index)))continue
    await run(arm,block,items)
  }
  for(const {index} of items){
    const g=rows.filter(r=>r.index===index)
    assert.deepEqual(g.map(r=>r.arm),order)
    assert(g.every(r=>r.input===g[0].input))
    assert.equal(g.find(r=>r.arm==='prior').ids,g.find(r=>r.arm==='lab').ids)
    if(prefill)assert.equal(g.find(r=>r.arm==='prior').tokens,g.find(r=>r.arm==='lab').tokens)
    if(g.every(r=>r.n>=128))long++
  }
  console.error('complete',block,long)
}
