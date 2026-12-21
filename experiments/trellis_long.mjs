// One warm loopback pair per question, alternating which engine runs first.
import {createServer} from 'node:http'
import {once} from 'node:events'
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {loadavg} from 'node:os'
import assert from 'node:assert/strict'
import {ask,child,worker} from './trellis_worker.mjs'

const dir=process.argv[2]
const read=f=>readFileSync(f,'utf8'),sha=t=>createHash('sha256').update(t).digest('hex')
const {list,sha256}=JSON.parse(read(dir+'/sources.json'))
const triple=Boolean(list[0].order),cache=triple?'.cache/uzu/force':'.cache/uzu/long'
const text=read(cache+'/'+sha256+'.json')
assert.equal(sha(text),sha256)
const prompts=JSON.parse(text)
const config=JSON.parse(read(dir+'/config.json'))
function startPrior(){
  const env={...process.env,LAB_SME:'1',LAB_STATE:cache+'/old/air/state.metallib'}
  delete env.LAB_QTIP
  return worker(cache+'/old/qwen-s',env)
}
const prior=triple?startPrior():null
const past=read(dir+'/chats.jsonl').split('\n').filter(Boolean).map(JSON.parse)
const server=createServer(async(req,res)=>{
  try{
    let data=''
    for await(const c of req)data+=c
    const {messages,max_tokens,model}=JSON.parse(data)
    const request=model==='prior'?prior.ask:ask
    const r=await request({user:messages[0].content,limit:max_tokens,...(triple?config[model]:config)})
    res.end(JSON.stringify({choices:[{message:{content:r.text}}],usage:{prompt_tokens:r.prompt_tokens,
      completion_tokens:r.tokens.length},ids:sha(JSON.stringify(r.ids)),ttft:r.ttft_ms,gpu:r.gpu_ms}))
  }catch(e){res.writeHead(500);res.end(String(e))}
})
async function run(arm,index=0,cap=8){
  const port=arm==='uzu'?18991:server.address().port
  const messages=[{role:'user',content:index?prompts[index]:'Why is the sky blue?'}]
  const body=JSON.stringify({model:arm,messages,max_tokens:cap,temperature:0,enable_thinking:false})
  const start=performance.now()
  const req=await fetch('http://127.0.0.1:'+port+'/v1/chat/completions',
    {method:'POST',body,headers:{'content-type':'application/json'},signal:AbortSignal.timeout(600000)})
  const raw=await req.text(),ms=performance.now()-start
  assert(req.ok,raw.slice(0,200))
  const r=JSON.parse(raw),answer=r.choices[0].message.content
  let ttft=r.ttft
  if(arm==='uzu'){
    const key='['+r.id.slice(0,8)+'] completed'
    let line
    for(let i=0;i<100&&!line;i++){
      line=read(process.env.LAB_UZU_LOG).split('\n').findLast(s=>s.includes(key))
      if(!line)await new Promise(resolve=>setTimeout(resolve,10))
    }
    assert(line?.includes('(0 cached'),line)
    ttft=1000*Number(line.match(/ttft ([0-9.]+)s/)[1])
  }
  const n=r.usage.completion_tokens,input=r.usage.prompt_tokens
  assert(n>=1&&n<=cap&&input>0&&ttft>0&&ttft<ms)
  if(index)writeFileSync(cache+'/'+index+'-'+arm+'.txt',answer)
  return {index,arm,cap,input,n,ms,ttft,tps:1000*(n-1)/(ms-ttft),gpu:r.gpu,ids:r.ids,
    sha:sha(answer),load:loadavg()[0],end:new Date().toISOString()}
}
try{
  server.listen(0,'127.0.0.1')
  await once(server,'listening')
  for(const arm of (triple?['prior','lab','uzu']:['lab','uzu']))console.error('warm',arm,(await run(arm)).ms)
  let complete=0
  for(const {index,cap,first,spare,order} of list){
    if(spare&&complete>=30)break
    const pair=past.filter(r=>r.index===index)
    for(const arm of order??(first==='lab'?['lab','uzu']:['uzu','lab'])){
      if(pair.some(r=>r.arm===arm))continue
      const r=await run(arm,index,cap)
      console.log(JSON.stringify(r))
      pair.push(r)
    }
    assert.equal(pair.length,triple?3:2)
    assert(pair.every(r=>r.input===pair[0].input))
    if(triple)assert.equal(pair.find(r=>r.arm==='lab').ids,pair.find(r=>r.arm==='prior').ids)
    if(pair.every(r=>r.n>=128))complete++
    console.error(index,complete,pair.map(r=>[r.arm,r.n,r.tps.toFixed(1)]))
  }
}finally{
  prior?.child.stdin.end()
  child.stdin.end()
  server.close()
}
