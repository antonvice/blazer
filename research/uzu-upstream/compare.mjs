// Compare local 0.7.5 builds serially. Run from the lab root with a fresh output file.
import { spawn, execFileSync } from 'node:child_process'
import { createHash } from 'node:crypto'
import { once } from 'node:events'
import { appendFileSync, closeSync, openSync, readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { setTimeout as delay } from 'node:timers/promises'
import assert from 'node:assert/strict'

const dir = resolve('.cache/uzu-contrib'), base = resolve('.cache/uzu')
const port = '18954'
const chats = JSON.parse(readFileSync(base + '/chats.json'))
const output = process.argv[2]
const order = process.argv.slice(3)
assert.ok(order.length && order.every(x => ['base','scratch'].includes(x)))
closeSync(openSync(output,'wx'))

for (const [block, arm] of order.entries()) {
  const log = dir + '/' + arm + '.log', fd = openSync(log,'w')
  const server = spawn(dir + '/' + arm, ['server','--model',base+'/split','--host','127.0.0.1',
    '--port',port,'--no-prefix-cache','--seed','123'], {cwd:base,stdio:['ignore',fd,fd]})
  closeSync(fd)
  const done = once(server,'exit')
  const read = () => readFileSync(log,'utf8')
  const memory = () => JSON.parse(execFileSync(dir+'/memory',[String(server.pid)]))
  try {
    for (let i = 0; !read().includes('Available at:'); ++i) {
      assert.ok(i < 300 && server.exitCode === null && !server.signalCode, read().slice(-450))
      await delay(250)
    }
    for (const task of ['warm','sphere','guitar','circuit','travel']) {
      const messages = task === 'warm' ? [{role:'user',content:'Say hello.'}] : chats[task]
      const start = performance.now()
      const r = await fetch('http://127.0.0.1:'+port+'/v1/chat/completions', {
        method:'POST',headers:{'content-type':'application/json'},signal:AbortSignal.timeout(120000),
        body: JSON.stringify({model:'uzu',messages,temperature:0,enable_thinking:false,max_tokens:task==='warm'?6:32})
      })
      const result = await r.json(), ms = performance.now()-start
      assert.ok(r.ok, JSON.stringify(result).slice(0,250))
      const content = result.choices[0].message.content
      const line = read().split('\n').find(s=>s.includes('['+result.id.slice(0,8)+'] completed'))
      assert.ok(content && line?.includes('(0 cached'), line)
      const row = {arm,block,task,ms, ...memory(), input:result.usage.prompt_tokens,n:result.usage.completion_tokens,
        ttft_ms:Number(line.match(/ttft ([0-9.]+)s/)[1])*1000,decode:Number(line.match(/decode \d+ tok @ ([0-9.]+)/)[1]),
        sha256:createHash('sha256').update(content).digest('hex')}
      console.log(arm,task,row.input,row.n,ms.toFixed(1),row.decode,row.footprint)
      appendFileSync(output,JSON.stringify(row)+'\n')
    }
  } finally {
    server.kill('SIGTERM')
    await done
  }
}
