// Six warmed configurations. Rotate both position and predecessor across blocks.
import {spawn,execFileSync} from 'node:child_process'
import {createServer} from 'node:http'
import {once} from 'node:events'
import {readFileSync,appendFileSync,existsSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {createHash} from 'node:crypto'
import {resolve} from 'node:path'
import {setTimeout as wait} from 'node:timers/promises'
import assert from 'node:assert/strict'

const dir=process.argv[2],test=process.argv[3]==='smoke'
const src='research/uzu-early/',d='.cache/bench001/',u=resolve('.cache/uzu')
const read=f=>readFileSync(f,'utf8'),sha=t=>createHash('sha256').update(t).digest('hex')
const record=(name,row)=>appendFileSync(dir+'/'+name+'.jsonl',JSON.stringify(row)+'\n')
const {list,sha256}=JSON.parse(read(src+'sources.json'))
const data=read(u+'/early/'+sha256+'.json')
assert.equal(sha(data),sha256)
const prompts=JSON.parse(data),checks=JSON.parse(read('research/v0.01/checks.json'))
const ids=new Map(read(src+'chats.jsonl').trim().split('\n').map(JSON.parse)
  .filter(r=>r.arm==='prior').map(r=>[r.index,r]))
const arms=['ours','mlx4','q2','uzu','mlx2','q4']
const env={...Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_'))),
  HF_HUB_OFFLINE:'1',TRANSFORMERS_OFFLINE:'1'}
const stamp=()=>new Date().toISOString()
async function run(arm,block,items){
  const uzu=arm==='uzu',gg=arm.startsWith('q'),pipe=!gg&&!uzu
  const port=19836,host='127.0.0.1',url='http://'+host+':'+port
  const model=arm==='q2'?d+'q2.gguf':'.cache/models/Qwen3.5-4B-Q4_K_M.gguf'
  const power=+execFileSync('pmset',['-g'],{encoding:'utf8'}).match(/lowpowermode\s+(\d)/)[1]
  const start=performance.now(),begin=stamp()
  const child=gg?spawn('.cache/stock-bin/llama-server',['-m',model,'-c','1024','-np','1','-ngl','all','-fa','on',
      '--no-cache-prompt','--cache-ram','0','--host',host,'--port',String(port)],{env}):
    uzu?spawn(u+'/0.7.5/mirai-aarch64-apple-darwin',['server','--model',u+'/split','--host',host,'--port',String(port),
      '--no-prefix-cache','--seed','123'],{env,cwd:u}):
    arm==='ours'?spawn(u+'/qwen-s',[],{env:{...env,LAB_PACKED_PREFILL:'1',LAB_FFN:'7',LAB_ROW_REUSE:'15',LAB_LAYERED:'1'}}):
    spawn(d+'lm/bin/python',['research/v0.01/mlx_worker.py',d+arm],{env})
  const done=once(child,'close'),session={block,arm,begin,power,pid:child.pid}
  let log='',server
  const collect=s=>{log+=s}
  child.stderr.on('data',collect)
  if(!pipe)child.stdout.on('data',collect)
  else{
    const stream=createInterface({input:child.stdout})[Symbol.asyncIterator]()
    server=createServer(async(req,res)=>{
      try{
        let body=''
        for await(const chunk of req)body+=chunk
        const {prompt,n_predict}=JSON.parse(body)
        child.stdin.write(JSON.stringify({prompt,limit:n_predict})+'\n')
        const row=await stream.next()
        assert(!row.done,log.slice(-400))
        const r=JSON.parse(row.value)
        assert(!r.error,r.error)
        res.end(JSON.stringify(r))
      }catch(e){res.writeHead(500);res.end(String(e))}
    })
  }
  const post=async(path,body)=>{
    const res=await fetch(url+path,{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify(body),signal:AbortSignal.timeout(90000)})
    const raw=await res.text()
    assert(res.ok,raw.slice(0,500))
    return JSON.parse(raw)
  }
  async function request(index,content,cap,kind){
    const prompt='<|im_start|>user\n'+content+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    const t0=performance.now()
    const r=uzu?await post('/v1/chat/completions',{model:'uzu',messages:[{role:'user',content}],
      max_tokens:cap,temperature:0,enable_thinking:false}):await post('/completion',{
      prompt,n_predict:cap,temperature:0,cache_prompt:false,return_tokens:true})
    const ms=performance.now()-t0
    let text,n,ttft,input,hash,output,stop
    if(uzu){
      const key='['+r.id.slice(0,8)+'] completed'
      for(let i=0;i<100&&!log.includes(key);i++)await wait(10)
      const line=log.split('\n').find(l=>l.includes(key))
      assert(line?.includes('(0 cached'),line)
      ttft=1000*Number(line.match(/ttft ([0-9.]+)s/)[1])
      text=r.choices[0].message.content??''
      n=r.usage.completion_tokens
      stop=line.includes("finish=stop")
      input=r.usage.prompt_tokens
    }else{
      text=gg?r.content:r.text
      n=gg?r.tokens_predicted:r.tokens.length
      stop=gg?r.stop_type==='eos':n<cap
      ttft=gg?r.timings.prompt_ms:r.ttft_ms
      input=gg?r.timings.prompt_n:r.ids.length
      if(gg){
        assert(!r.timings.cache_n&&!r.truncated)
        if(kind==='full')hash=sha(JSON.stringify((await post('/tokenize',{content:prompt,add_special:false,parse_special:true})).tokens))
      }else{
        assert(!r.cached_tokens&&!r.submission)
        hash=sha(JSON.stringify(r.ids))
      }
      output=sha(JSON.stringify(r.tokens))
    }
    if(kind==='full'||kind==='probe'){
      assert.equal(input,ids.get(index).input)
      if(hash)assert.equal(hash,ids.get(index).ids)
    }
    assert(n>=0&&n<=cap&&input>0&&ttft>=0&&ms>0&&(n<2||ms>ttft),JSON.stringify({n,cap,input,ttft,ms}))
    return {index,kind,block,arm,input,n,cap,ms,ttft,stop,chars:text.trim().length,ids:hash,output,sha:sha(text),trim:sha(text.trimEnd()),
      ...(kind==='check'||test?{text}:{}),...(kind==='full'?JSON.parse(execFileSync(u+'/early/memory',[String(child.pid)])):{})}
  }
  try{
    if(server){server.listen(port,host);await once(server,'listening')}
    const marker=uzu?'Available at:':gg?'listening on': 'Ready'
    for(let i=0;!log.includes(marker);i++){
      assert(child.exitCode===null&&i<3000,log.slice(-800))
      await wait(20)
    }
    session.ready=performance.now()-start
    for(let i=0;;i++){
      try{
        session.warm=(await request(null,'Why is the sky blue?',8,'warm')).ms
        break
      }catch(e){
        if(e.cause?.code!=='ECONNREFUSED'||i>=50||child.exitCode!==null)throw e
        await wait(50)
      }
    }
    for(const {index,hash} of items){
      assert.equal(sha(prompts[index]),hash)
      const r=await request(index,prompts[index],test?6:128,'full')
      record('measure',r)
      console.error(block,arm,index,r.input,r.n,r.ttft.toFixed(),r.ms.toFixed(),test?r.text:'')
    }
    for(const {index} of items)record('measure',await request(index,prompts[index],1,'probe'))
    for(let i=block*2;i<block*2+2;i++)record('measure',await request(i,checks[i][0],16,'check'))
    session.ok=true
  }finally{
    if(server)server.close()
    if(child.exitCode===null){if(pipe)child.stdin.end();else child.kill()}
    const [exit,signal]=await done
    appendFileSync(dir+'/process.log',log+'\n')
    record('sessions',{...session,exit,signal,end:stamp()})
    assert(exit===0||(!pipe&&signal==='SIGTERM'),log.slice(-600))
  }
}
const completed=[]
if(process.argv[3]==='resume'){
  const rows=f=>read(dir+'/'+f+'.jsonl').trim().split('\n').map(JSON.parse)
  const ms=rows('measure')
  for(const r of rows('sessions')){
    if(!r.ok){assert(!r.warm&&r.end);continue}
    const g=ms.slice(12*completed.length,12*completed.length+12)
    assert(g.length===12&&g.every(t=>t.arm===r.arm&&t.block===r.block))
    completed.push(r.block+'-'+r.arm)
  }
  assert.equal(ms.length,12*completed.length)
}else assert(!existsSync(dir+'/measure.jsonl'))
for(let block=0;block<(test?1:6);block++){
  const items=list.slice(5*block,5*block+(test?1:5))
  for(const i of [0,1,5,2,4,3]){
    const key=arms[(i+block)%6]
    if(completed.length)assert.equal(completed.shift(),block+'-'+key)
    else await run(key,block,items)
  }
}
