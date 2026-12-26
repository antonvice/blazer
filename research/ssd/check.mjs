// Run from the checkout root with either fixture16.gguf or --granite. One Metal worker at a time.
import assert from 'node:assert/strict'
import {spawn,spawnSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import {mkdtempSync,readFileSync,writeFileSync} from 'node:fs'
import {createServer} from 'node:net'
import {once} from 'node:events'
import {setTimeout as sleep} from 'node:timers/promises'

const d=mkdtempSync('.cache/moe-io/check-'), bin=process.env.QWEN_CLI??'.cache/native/blazer'
const trained=process.argv.includes('--granite')
const common=['--model',trained?'.cache/moe-io/granite.gguf':'.cache/moe-io/fixture16.gguf','--context','512']
const prompt='Describe the seasons in Kyoto.'
const opts=['--fit','on','--moe-cache-mib',trained?'348':'22','--expert-stats','--cache-type-k','q8_0','--cache-type-v','q8_0']
const hash=b=>createHash('sha256').update(b).digest('hex')
const reports=(s,name)=>s.split('\n').filter(x=>x.includes('blazer-'+name+' ')).map(x=>
  Object.fromEntries([...x.matchAll(/(\w+)=(\d+)(?=\s|$)/g)].map(([,k,v])=>[k,Number(v)])))
const records=[]
function run(label,args,question=prompt){
  const path=d+'/'+label
  const r=spawnSync(bin,[process.cwd(),'run',...common,'--tokens','32',question,...args],{
    env:{...process.env,LLAMA_MOE_CACHE_TRACE:path+'.trace'},timeout:90000})
  const log=r.stderr.toString()
  writeFileSync(path+'.log',log)
  assert.equal(r.status,0,log.slice(-1000))
  assert(r.stdout.length)
  const [stats]=reports(log,'moe'),[pred]=reports(log,'predict'),[io]=reports(log,'ssd')
  const record={label,output:hash(r.stdout),routing:hash(readFileSync(path+'.trace')),stats,pred,io}
  assert(stats?.hits && stats?.misses && stats.adjacent>0)
  if(args.includes('--ssd-experts')||args.includes('--prefetch-experts')||args.includes('--memory-mib'))
    assert(io?.active && io.direct_bytes>0)
  if(args.includes('--prefetch-experts'))assert(pred?.used_bytes>0 && pred.guessed_bytes>pred.used_bytes)
  records.push(record)
  console.log(label,record.output.slice(0,10),record.routing.slice(0,10),stats.hits,stats.misses,pred??'')
  return [record.output,record.routing]
}
console.log(d)
const control=run('mmap',opts)
for(const [label,settings] of [['ssd',['--ssd-experts']],['one',['--prefetch-experts','1']],['two',['--prefetch-experts','2']]])
  assert.deepEqual(run(label,[...opts,...settings]),control)
assert.deepEqual(run('auto',['--memory-mib','1024','--expert-stats']),control)
const doc=prompt.repeat(16)
assert.deepEqual(run('large-ssd',[...opts,'--prefetch-experts','2'],doc),run('large-mmap',opts,doc))
const listener=createServer().listen(0,'127.0.0.1')
await once(listener,'listening')
const {port}=listener.address()
await new Promise(resolve=>listener.close(resolve))
const server=spawn(bin,[process.cwd(),'serve',...common,...opts,'--fresh','--prefetch-experts','1','--port',String(port)],{stdio:['ignore','ignore','pipe']})
let logs=''
server.stderr.on('data',s=>logs+=s)
const exit=once(server,'exit')
const url='http://127.0.0.1:'+port
const results=[]
try{
  for(let i=0;i<300;i++){
    if(server.exitCode!=null||server.signalCode!=null||i===299)throw Error(logs.slice(-1200))
    if(await fetch(url+'/health').then(r=>r.ok,()=>false))break
    await sleep(100)
  }
  for(const q of [prompt,'Why does snow melt?',prompt]){
    const response=await fetch(url+'/completion',{method:'POST',headers:{'content-type':'application/json'},
      body:JSON.stringify({prompt:q,n_predict:24,temperature:0,cache_prompt:false,return_tokens:true}),signal:AbortSignal.timeout(30000)})
    assert(response.ok,await (response.ok?'':response.text()))
    const r=await response.json()
    assert.equal(r.timings.cache_n,0)
    assert(r.tokens.length>0)
    results.push(hash(JSON.stringify(r.tokens)))
  }
}finally{
  server.kill('SIGTERM')
  const timeout=setTimeout(()=>server.kill('SIGKILL'),5000)
  await exit
  clearTimeout(timeout)
  writeFileSync(d+'/server.log',logs)
}
const sessions=reports(logs,'moe')
assert.equal(results[0],results[2])
assert.deepEqual(sessions.map(x=>x.request),[1,2,3])
assert.equal(sessions[0].prior_request,0)
assert(sessions.slice(1).every(x=>x.prior_request>0 && x.retained>0))
writeFileSync(d+'/verified.json',JSON.stringify({records,sessions,results},null,2)+'\n')
console.log('Verified cross-request reuse',sessions.map(x=>[x.prior_request,x.retained]))
