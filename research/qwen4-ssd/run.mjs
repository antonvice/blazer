// Run one server to completion before starting another. Output goes to a fresh directory.
import assert from 'node:assert/strict'
import {spawn,spawnSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {appendFileSync,existsSync,mkdtempSync,readFileSync,writeFileSync} from 'node:fs'
import {createInterface} from 'node:readline'
import {once} from 'node:events'
import {createServer} from 'node:net'
import {request} from 'node:http'
import {Readable} from 'node:stream'
import {setTimeout as sleep} from 'node:timers/promises'
const root='research/qwen4-ssd/', tmp='.cache/q4moe/'
const chats=JSON.parse(readFileSync(process.env.CHATS??root+'chats.json'))
const out=mkdtempSync(tmp+'run-')
const [engines='stock,blazer',start='0',count='4',tokens='32']=process.argv.slice(2)
const model=process.env.MODEL??tmp+'Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-Q4_K_XL-00001-of-00002.gguf'
const cache=process.env.CACHE??'6144', batch=process.env.UBATCH??'32'
const context=process.env.CONTEXT??'512'
const hash=value=>createHash('sha256').update(JSON.stringify(value)).digest('hex')
const controls=new Map()
const prefix=process.env.PREFIX_MIB
const warm=['Warmup','Name one fruit commonly used in pies.']
console.log(out)
assert(existsSync(model))
async function test(engine){
  const path=out+'/'+engine
  const bin={probe:'.cache/q4sched/probe/',current:'.cache/q4sched/current/',scheduled:'.cache/native/build/bin/',baseline:'.cache/q4ctx/before/',stock:'.cache/stock-bin/',blazer:'.cache/native/build/bin/',previous:tmp+'previous/',demand:'.cache/native/build/bin/'}[engine]
  assert(bin)
  const ps=spawnSync('ps',['-axo','comm=,args='],{encoding:'utf8'})
  assert.equal(ps.status,0)
  assert(!ps.stdout.split('\n').some(line=>/^\s*(?:\S*\/)?llama-(server|cli)\s/.test(line)&&line.includes(model.split('/').at(-1))), 'Target model already running')
  const listener=createServer().listen(0,'127.0.0.1')
  await once(listener,'listening')
  const {port}=listener.address()
  await new Promise(resolve=>listener.close(resolve))
  const url='http://127.0.0.1:'+port
  const args=['-m',model,'--offline','--host','127.0.0.1','--port',String(port),'-t','4','-tb','4','-np','1','-c',context,'-ub',batch,
    '-fa','on','--temp','0','--no-warmup','--reasoning','off','-dev','MTL0','-ngl','999','--fit','off',
    '--cpu-moe','--moe-cache-mib',cache,'--no-repack','--load-mode','mmap','--cache-type-k','f16','--cache-type-v','f16',
    ...(prefix?['--cache-prompt','--cache-ram',prefix]:['--ctx-checkpoints','0','--no-cache-prompt'])]
  const env={...process.env,DYLD_LIBRARY_PATH:process.cwd()+'/'+bin,LLAMA_MOE_CACHE_WARM:'0',LLAMA_MOE_CACHE_DEVICE:'0',LLAMA_MOE_CACHE_IN_GRAPH:'0'}
  if(engine!=='stock')Object.assign(env,{LLAMA_MOE_CACHE_DIRECT_IO:'1',BLAZER_EXPERT_STATS:'1', BLAZER_LOOKAHEAD:['demand','probe'].includes(engine)?'0':'1',BLAZER_ADAPT_READS:'1'})
  if(process.env.TRACE)env.LLAMA_MOE_CACHE_TRACE=path+'.trace'
  writeFileSync(path+'.args.json',JSON.stringify({bin,args},null,2))
  const began=performance.now()
  const worker=spawn(bin+'llama-server',args,{env,stdio:['ignore','ignore','pipe']})
  const exit=once(worker,'exit')
  let logs='',sample,peakRSS=0,peakFoot=0,pressure=0
  worker.stderr.on('data',buf=>{logs+=buf;appendFileSync(path+'.log',buf)})
  const monitor=spawn(tmp+'memory',[String(worker.pid)])
  const stopped=once(monitor,'exit')
  createInterface({input:monitor.stdout}).on('line',s=>{
    sample=s.split(' ').map(Number)
    pressure=Math.max(pressure,sample[4])
    if(pressure>=4&&!worker.killed){
      console.error('Critical memory pressure, unloading',engine)
      worker.kill('SIGTERM')
    }
    peakRSS=Math.max(peakRSS,sample[0])
    peakFoot=Math.max(peakFoot,sample[1])
  })
  async function post(route,body){
    // Node fetch can time out an idle stream after five minutes of prefill.
    if(route==='/completion' && (+context>=8192 || body.prompt.length>1024)){
      return new Promise((resolve,reject)=>{
        const req=request(url+route,{method:'POST',headers:{'content-type':'application/json'},signal:AbortSignal.timeout(1800000)},res=>{
          if(res.statusCode!==200){res.resume();reject(Error('Completion HTTP '+res.statusCode));return}
          resolve({body:Readable.toWeb(res)})
        })
        req.on('error',reject)
        req.end(JSON.stringify(body))
      })
    }
    const r=await fetch(url+route,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body),signal:AbortSignal.timeout(1200000)})
    if(!r.ok)throw Error((await r.text()).slice(-900))
    return r
  }
  try{
    while(!await fetch(url+'/health').then(r=>r.ok,()=>false)){
      if(worker.exitCode!=null||worker.signalCode!=null||performance.now()-began>150000) throw Error(logs.slice(-1500))
      await sleep(100)
    }
    const loadMs=performance.now()-began
    console.log(engine,'ready',Math.round(loadMs),'ms')
    for(const [label,...text] of [warm,...chats.slice(+start,+start + +count)]){
      const cap=label===warm[0]?4:typeof text[0]==='number'?text.shift():+tokens
      const messages=text.map((content,i)=>({role:i%2?'assistant':'user',content}))
      const {prompt}=await (await post('/apply-template',{messages,chat_template_kwargs:{enable_thinking:false}})).json()
      const {tokens:input}=await (await post('/tokenize',{content:prompt,parse_special:true,add_special:true})).json()
      assert(input.length&&input.length+cap<+context)
      assert(sample)
      peakRSS=sample[0];peakFoot=sample[1];pressure=sample[4]
      const io=sample[3], offset=logs.length
      const t0=performance.now(),ids=[],milestones=[]
      let first,last,timings,answer='',promptIO
      const r=await post('/completion',{prompt:input,n_predict:cap,temperature:0,cache_prompt:!!prefix,return_tokens:true,stream:true})
      let rest=''
      for await(const data of r.body.pipeThrough(new TextDecoderStream())){
        const lines=(rest+data).split('\n')
        rest=lines.pop()
        for(const line of lines){
          if(!line.startsWith('data:')||line.includes('[DONE]'))continue
          const event=JSON.parse(line.slice(5))
          if(event.error)throw Error(JSON.stringify(event.error))
          if(event.tokens?.length){
            last=performance.now()
            first??=last
            promptIO??=sample[3]-io
            ids.push(...event.tokens)
            if(ids.length%64===0) milestones.push([ids.length,last-t0,sample[3]-io])
          }
          answer+=event.content??''
          timings=event.timings??timings
        }
      }
      const ms=performance.now()-t0
      await sleep(60)
      // The server holds incomplete UTF-8 bytes until a character is printable.
      // A combined event carries just the final ID. Count decode steps on the server.
      assert(first&&last>first&&timings&&ids.length<=timings.predicted_n&&answer,JSON.stringify({ids,timings,answer}))
      if(!prefix)assert.equal(timings.cache_n,0)
      assert.equal(input.length,timings.prompt_n+timings.cache_n)
      // Older builds print the hot list in fragments. An async server timestamp
      // can land immediately after the last digit of the byte count.
      const lines=logs.slice(offset).replace(/\d\.\d\d\.\d{3}\.\d{3} [IEWD] /g,'\n').split('\n')
      const read=name=>Object.fromEntries([...(lines.find(l=>l.includes('blazer-'+name+' '))??'').matchAll(/(\w+)=(\d+)(?=\s|$)/g)].map(([,k,v])=>[k,+v]))
      const stats=read('moe'),pred=read('predict'),scheduler=read('time')
      if(engine==='scheduled') assert(scheduler.scored>0 && scheduler.promoted!=null,logs.slice(-1500))
      if(engine==='current') assert.equal(scheduler.scored,undefined)
      if(engine!=='stock'&&!prefix)assert(stats.uploaded>0&&pred.guessed_bytes!=null,logs.slice(-850))
      const row={engine,label,cap,context:+context,milestones,promptIO,cacheMiB:+cache,ubatch:+batch,loadMs,input:input.length,inputHash:hash(input),output:timings.predicted_n,streamIds:ids.length,outputHash:hash(ids),
        ttft:first-t0,tps:1000*(timings.predicted_n-1)/(last-first),ms,peakRSS,peakFoot,pressure,lifetimeFoot:sample[2],diskBytes:sample[3]-io,stats,pred,timings,answer}
      if(engine==='scheduled') row.scheduler=scheduler
      appendFileSync(out+'/runs.jsonl',JSON.stringify(row)+'\n')
      console.log(engine,label,row.input,row.output,Math.round(row.ttft),row.tps.toFixed(2),Math.round(peakRSS/1048576),Math.round(peakFoot/1048576),pred.guessed_bytes,pred.used_bytes,answer.slice(0,30))
      if(controls.has(label)) {
        const other=controls.get(label)
        assert.equal(other.inputHash,row.inputHash)
        if(other.outputHash!==row.outputHash)console.warn('Output diverged',label)
      } else controls.set(label,row)
    }
  }finally{
    worker.kill('SIGTERM')
    const timer=setTimeout(()=>worker.kill('SIGKILL'),15000)
    const [code,signal]=await exit
    clearTimeout(timer)
    await stopped
    console.log(engine,'unloaded',code??signal)
    if(code!==0)console.warn('Check worker exit',engine,logs.slice(-250))
  }
  if(engine!=='stock')assert(/direct_bytes=[1-9]\d* active=1/.test(logs),logs.slice(-500))
}
for(const engine of engines.split(','))await test(engine)
