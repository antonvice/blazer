// Paired local blocking HTTP. Test the selected expanded kernel and separate controls.
import {createServer} from 'node:http'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {once} from 'node:events'
import {loadavg} from 'node:os'
import assert from 'node:assert/strict'
import {ask,child} from './trellis_worker.mjs'
const sha=t=>createHash('sha256').update(t).digest('hex')
const read=f=>readFileSync(f,'utf8')
const chats=read('.cache/uzu/chats.json')
assert.equal(sha(chats),JSON.parse(read('research/fuse/sources.json')).sha256)
const tasks=JSON.parse(chats),limit=16
const test=['guitar','sphere','circuit','facts','travel','ethics']
const choice=JSON.parse(read(process.argv[2]+'/choice.json'))
const tuned=choice.parts!==undefined
const arms=tuned?['uzu','prior','tuned']:['uzu','mojo','sdot']
if(!tuned&&process.env.LAB_QTIP)arms.push('packed')
const warm=[{role:'user',content:'What is the capital of France? Answer in one sentence.'}]
const think='<think>'+'\n\n</think>\n\n'
const format=messages=>messages.map(m=>'<|im_start|>'+m.role+'\n'+(m.role==='assistant'?think:'')+
  m.content.trim()+'<|im_end|>\n').join('')+'<|im_start|>assistant\n'+think
const server=createServer(async(req,res)=>{
  try{
    let s=''
    for await(const chunk of req)s+=chunk
    const {messages,max_tokens,model}=JSON.parse(s)
    const rows=model==='sdot'?0:model==='packed'?5:model==='prior'?2:choice.rows
    const options=model==='tuned'?{parts:choice.parts,batch:choice.batch}:{}
    const r=await ask({prompt:format(messages),limit:max_tokens,rows,...options})
    res.end(JSON.stringify({ttft:r.ttft_ms,gpu:r.gpu_ms,ids:sha(JSON.stringify(r.ids)),
      choices:[{message:{content:r.text}}],usage:{prompt_tokens:r.prompt_tokens,completion_tokens:r.tokens.length}}))
  }catch(e){res.writeHead(500);res.end(String(e))}
})
async function run(arm,task,round){
  const messages=task?tasks[task]:warm
  const port=arm==='uzu'?18991:server.address().port
  const body=JSON.stringify({model:arm,messages,temperature:0,enable_thinking:false,max_tokens:task?limit:6})
  const start=performance.now()
  const req=await fetch('http://127.0.0.1:'+port+'/v1/chat/completions',{method:'POST',body,headers:{'content-type':'application/json'},signal:AbortSignal.timeout(180000)})
  const raw=await req.text(),ms=performance.now()-start
  assert(req.ok,raw.slice(0,180))
  const r=JSON.parse(raw),text=r.choices[0].message.content
  let ttft=r.ttft
  if(arm==='uzu'){
    const log=read(process.env.LAB_UZU_LOG||'.cache/uzu/split.log').split('\n').find(s=>s.includes('['+r.id.slice(0,8)+'] completed'))
    assert(log?.includes('(0 cached'),log)
    ttft=Number(log.match(/ttft ([0-9.]+)s/)[1])*1000
  }
  const n=r.usage.completion_tokens
  assert(n>1&&n<=limit&&text&&ttft>0&&ttft<ms)
  return {task,round,arm,ms,ttft,n,input:r.usage.prompt_tokens,rate:1000*(n-1)/(ms-ttft),
    gpu:r.gpu,ids:r.ids,sha:sha(text),trimmed:sha(text.trim()),load:loadavg()[0],end:new Date().toISOString()}
}
// Same worker and prompt, one generated token. Keep both orders for every pair.
async function prefill(){
  const first=new Map()
  for(const batch of [16,32])await ask({user:warm[0].content,batch,limit:1})
  for(const round of [1,2])for(const [i,task] of test.entries()){
    for(const batch of (round+i)%2?[16,32]:[32,16]){
      const r=await ask({prompt:format(tasks[task]),limit:1,batch})
      assert.equal(r.tokens.length,1)
      if(!first.has(task))first.set(task,r.tokens[0])
      console.log(JSON.stringify({round,task,batch,ms:r.ttft_ms,gpu:r.gpu_ms,n:r.prompt_tokens,
        token:r.tokens[0],equal:r.tokens[0]===first.get(task)}))
    }
  }
}
async function validate(){
  const history=read(process.argv[2]+'/chats.jsonl').trim().split('\n').map(JSON.parse)
  for(const task of test){
    const prev=arm=>history.filter(r=>r.task===task&&r.arm===arm)
    const r=await ask({prompt:format(tasks[task]),limit,batch:Number(process.argv[4]||16)})
    const ids=sha(JSON.stringify(r.ids)),reply=sha(r.text)
    assert.equal(prev('tuned').length,2)
    assert(prev('tuned').every(a=>a.ids===ids))
    assert.equal(r.tokens.length,limit)
    assert.equal(prev('uzu').length,2)
    console.log(JSON.stringify({task,ids,reply,tokens:r.tokens,ttft:r.ttft_ms,ms:r.ms,
      reference:prev('uzu').map(a=>a.sha===reply),prior:prev('prior').map(a=>a.sha===reply)}))
  }
}
async function race(){
  server.listen(0,'127.0.0.1')
  await once(server,'listening')
  // Load all buffers before starting either warm-up.
  await ask({user:'Hi',limit:2})
  for(const a of arms)console.error(await run(a,null,0))
  for(const round of [1,2])for(const [j,task] of test.entries()){
    const k=j%arms.length,order=arms.slice(k).concat(arms.slice(0,k))
    for(const arm of round===1?order:order.reverse()) console.log(JSON.stringify(await run(arm,task,round)))
  }
}
try{
  if(process.argv[3]==='validate')await validate()
  else if(process.argv[3]==='prefill')await prefill()
  else await race()
}finally{
  if(server.listening)server.close()
  child.stdin.end()
}
