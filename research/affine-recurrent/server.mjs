// Run against a local MLX checkpoint, with no other lab worker resident.
import assert from 'node:assert/strict'
import {spawn} from 'node:child_process'
import {closeSync,mkdirSync,openSync,unlinkSync} from 'node:fs'
import {once} from 'node:events'
import {waitForMemory} from './memory.mjs'
import {createServer} from 'node:net'
import {setTimeout as sleep} from 'node:timers/promises'

const model=process.argv[2]||'.cache/models/mlx-4bit'
mkdirSync('.cache/affine-long',{recursive:true})
const lock='.cache/affine-long/running'
const cmd=process.env.QWEN_CLI?[process.env.QWEN_CLI,process.cwd()]:['./qwen']
const host='127.0.0.1'
closeSync(openSync(lock,'wx'))
let server
try {
  await waitForMemory(model==='.cache/models/mlx-4bit')
  const probe=createServer().listen(0,host)
  await once(probe,'listening')
  const {port}=probe.address()
  probe.close()
  const url='http://'+host+':'+port+'/v1'
  server=spawn(cmd[0],[...cmd.slice(1),'serve','--model',model,'--port',String(port)],{stdio:'inherit'})
  await once(server,'spawn')
  for(let i=0;;i++){
    assert(i<120,'server readiness timed out')
    assert.equal(server.exitCode,null,'server stopped before it was ready')
    const res=await fetch(url+'/models',{signal:AbortSignal.timeout(2000)}).catch(()=>null)
    if(res?.ok)break
    await sleep(1000)
  }
  assert.equal(server.exitCode,null)
  const body={model:'default_model',temperature:0,max_tokens:32,chat_template_kwargs:{enable_thinking:false},
      messages:[{role:'user',content:'What is six times seven? Reply with the digits only.'}]}
  const res=await fetch(url+'/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body),signal:AbortSignal.timeout(120000)})
  assert.equal(res.status,200)
  const reply=await res.json()
  const {role,content}=reply.choices[0].message
  assert.equal(role,'assistant')
  assert.match(content,/\b42\b/)
  console.log(JSON.stringify({model,status:res.status,role,content,usage:reply.usage}))
} finally {
  if(server?.pid&&server.exitCode===null&&server.signalCode===null){
    server.kill()
    await once(server,'exit')
  }
  unlinkSync(lock)
}
