// Only trace the source build. Score the unmodified vendor release.
import {spawn} from 'node:child_process'
import {openSync,readFileSync,writeFileSync} from 'node:fs'
import {once} from 'node:events'
import {resolve} from 'node:path'
import assert from 'node:assert/strict'
const base=resolve('.cache/uzu'),dir=resolve(process.argv[2]),trace=process.argv[3]==='trace'
const long=process.argv[3]==='long'
const address='http://127.0.0.1:18991/v1/'
const env={...process.env}
delete env.LAB_UZU_TRACE
if(trace)env.LAB_UZU_TRACE=dir
const log=dir+'/server.log',fd=openSync(log,long?'a':'wx')
const bin=trace?'ref/target/debug/cli':'0.7.5/mirai-aarch64-apple-darwin'
const previous=long?readFileSync(log).length:0
const server=spawn(base+'/'+bin,['server','--model',base+'/split','--host','127.0.0.1','--port','18991','--no-prefix-cache','--seed','123'],{env,cwd:base,stdio:['ignore',fd,fd]})
const done=once(server,'exit')
try{
  for(let i=0;i<300;i++){
    assert(server.exitCode===null,readFileSync(log,'utf8').slice(-450))
    if(readFileSync(log).subarray(previous).toString().includes('Available at:'))break
    await new Promise(r=>setTimeout(r,500))
  }
  assert(readFileSync(log).subarray(previous).toString().includes('Available at:'))
  if(trace){
    const index=process.argv[4]
    const extended=Boolean(env.LAB_UZU_PROMPT)
    let messages
    if(extended){
      const {sha256}=JSON.parse(readFileSync('research/uzu-long/final/sources.json'))
      const prompts=JSON.parse(readFileSync(base+'/long/'+sha256+'.json'))
      assert(prompts[index])
      messages=[{role:'user',content:prompts[index]}]
    }else messages=JSON.parse(readFileSync(base+'/chats.json'))[index||'guitar']
    const req=await fetch(address+'chat/completions',{method:'POST',headers:{'content-type':'application/json'},
      body:JSON.stringify({model:'uzu',messages,temperature:0,enable_thinking:false,max_tokens:extended?Number(env.LAB_UZU_LIMIT||512):16})})
    const out=await req.text()
    writeFileSync(dir+'/response.json',out)
    assert(req.ok,out.slice(0,250))
  }else{
    const client=spawn(process.execPath,[long?'experiments/trellis_long.mjs':'experiments/trellis_compare.mjs',dir],{
      env:{...env,LAB_UZU_LOG:log},stdio:['ignore',openSync(dir+'/chats.jsonl',long?'a':'wx'),'inherit']})
    assert.equal((await once(client,'exit'))[0],0)
  }
}finally{
  if(server.exitCode===null)server.kill()
  await done
}
