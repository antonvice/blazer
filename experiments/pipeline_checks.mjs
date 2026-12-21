// Run against a dedicated local server and assert that each request took the intended path.
import {spawn} from 'node:child_process'
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {setTimeout as wait} from 'node:timers/promises'

const [build,base,out]=process.argv.slice(2)
const port=18985, url='http://127.0.0.1:'+port
const log=out+'/session.log'
const rows=fs.readFileSync(base+'/sample/requests.jsonl','utf8').trim().split('\n').map(JSON.parse)
const tasks=JSON.parse(fs.readFileSync(base+'/sample/prompts.json','utf8'))
const reference=task=>rows.find(r=>r.task===task && r.arm==='stock-q4').text
const post=(body,signal)=>fetch(url+'/v1/completions',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({model:'qwen4b',temperature:0,cache_prompt:false,prompt:tasks.dinner.prompt,...body}),
  signal:signal??AbortSignal.timeout(90000)})
const marks=()=>fs.readFileSync(log,'utf8').split('\n').filter(l=>l.includes('LAB_PIPE_PAIR'))
const records=[]
async function check(name,params,expected,finish,pairs){
  const start=marks().length
  const res=await post(params)
  const data=await res.json()
  if(!res.ok) throw Error(JSON.stringify(data))
  const answer=data.choices[0]
  const observed=marks().length-start
  assert.equal(answer.finish_reason,finish)
  if(expected!=null) assert.equal(answer.text,expected)
  assert.equal(observed,pairs,name)
  if(finish==='length') assert.equal(data.usage.completion_tokens,params.max_tokens)
  records.push({name,finish,pairs:observed,text:answer.text,n:data.usage.completion_tokens})
  return answer
}
if(await fetch(url+'/health',{signal:AbortSignal.timeout(2000)}).then(()=>true,()=>false)) throw Error('port busy')
fs.mkdirSync(out)
const fd=fs.openSync(log,'wx')
const server=spawn('bash',['experiments/pipeline_serve.sh',build,String(port)],{
  env:{...process.env,LAB_PIPE_TRACE:'1'},stdio:['ignore',fd,fd]})
const closed=new Promise(resolve=>server.once('exit',resolve))
try{
  for(let n=0;n<240;n++){
    if(server.exitCode!=null||n===239) throw Error('server startup failed')
    if(await fetch(url+'/health',{signal:AbortSignal.timeout(2000)}).then(r=>r.ok,()=>false)) break
    await wait(250)
  }
  await check('one',{max_tokens:1},'**','length',0)
  await check('two',{max_tokens:2},'**Quick','length',0)
  await check('odd',{max_tokens:7},'**Quick Lemon Chickpea &','length',3)
  await check('stop on first of pair',{max_tokens:12,stop:['Quick']},'**','stop',1)
  await check('fresh after stop',{max_tokens:24,prompt:tasks.explain.prompt},reference('explain'),'length',11)
  const biased=await check('bias fallback',{max_tokens:4,logit_bias:{'332':-100}},null,'length',0)
  assert(!biased.text.startsWith('**'))
  await check('non-greedy fallback',{max_tokens:4,temperature:0.7,seed:123},null,'length',0)
  const cancel=new AbortController()
  const res=await post({max_tokens:128,stream:true},AbortSignal.any([cancel.signal,AbortSignal.timeout(60000)]))
  assert(res.ok)
  let text=''
  for await (const chunk of res.body.pipeThrough(new TextDecoderStream())){
    text+=chunk
    if(text.includes('Quick')){cancel.abort();break}
  }
  assert(cancel.signal.aborted && !text.includes('[DONE]'))
  const canceled=()=>{
    const content=fs.readFileSync(log,'utf8')
    const id=/cancel task, id_task = (\d+)/.exec(content)?.[1]
    return id && content.includes('task '+id+' | stop processing:')
  }
  for(let i=0;i<100 && !canceled();i++) await wait(50)
  assert(canceled(),'server did not release the canceled task')
  records.push({name:'cancel mid-stream',aborted:true,serverObserved:true})
  await check('fresh after cancellation',{max_tokens:24},reference('dinner'),'length',11)
  await check('fresh different history',{max_tokens:24,prompt:tasks.followup.prompt},reference('followup'),'length',11)
  const start=marks().length
  const messages=JSON.parse(fs.readFileSync('experiments/conversation.json','utf8')).followup
  const chat=await fetch(url+'/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({model:'qwen4b',temperature:0,cache_prompt:false,max_tokens:24,messages,
      chat_template_kwargs:{enable_thinking:false}}),signal:AbortSignal.timeout(90000)})
  const data=await chat.json()
  if(!chat.ok) throw Error(JSON.stringify(data))
  assert.equal(data.choices[0].message.content,reference('followup'))
  assert.equal(data.choices[0].finish_reason,'length')
  assert.equal(data.usage.completion_tokens,24)
  assert.equal(marks().length-start,11)
  records.push({name:'chat endpoint with history',pairs:11,text:data.choices[0].message.content,n:24})
  const trace=marks()
  const early=trace.filter(m=>m.includes('early=1')).length
  assert(early>0,'No second pass submitted while first token was pending')
  fs.writeFileSync(out+'/checks.json',JSON.stringify({records,early,pairs:trace.length},null,2)+'\n')
  console.log('Passed',records.length,'session checks, observed',early,'early submissions')
}finally{
  server.kill('SIGTERM')
  await closed
  fs.closeSync(fd)
}
