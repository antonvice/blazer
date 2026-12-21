// Run from the repo root after check.sh. Test the public CLI independently of the probe.
import { spawn, execFileSync } from 'node:child_process'
import { once } from 'node:events'
import { openSync } from 'node:fs'
import { setTimeout as delay } from 'node:timers/promises'
import assert from 'node:assert/strict'

const port = '18953'
const url = 'http://127.0.0.1:' + port
const log = openSync('.cache/moe/server.log', 'w')
const server = spawn('./qwen', ['serve', '--model', 'moe', '--port', port],
  { stdio: ['ignore', log, log], env: { ...process.env, LAB_TRACE: '1' } })
const stopped = once(server, 'exit')
const messages = []
async function reply(prompt, pattern, cap) {
  messages.push({ role: 'user', content: prompt })
  const start = performance.now()
  const result = await fetch(url + '/v1/chat/completions', {
    method: 'POST', headers: {'content-type': 'application/json'},
    body: JSON.stringify({ model: 'qwen', messages, temperature: 0, max_tokens: cap }),
    signal: AbortSignal.timeout(120000)
  })
  const data = await result.json()
  assert.ok(result.ok, JSON.stringify(data))
  const content = data.choices[0].message.content
  console.log(JSON.stringify({ prompt, content, ms: performance.now()-start, usage: data.usage, timings: data.timings }))
  assert.match(content, pattern)
  messages.push({ role: 'assistant', content })
}
try {
  for (let i = 0; ; i++) {
    assert.ok(i < 480 && server.exitCode === null && !server.signalCode, 'check .cache/moe/server.log')
    if (await fetch(url + '/health').then(r => r.ok, () => false)) break
    await delay(250)
  }
  await reply('My locker number is 7419. Say OK.', /OK/i, 12)
  await reply('What is my locker number? Return only the number.', /7419/, 16)
  messages.length = 0
  await reply('Why do we see lightning before hearing thunder? Give a clear explanation for a curious child.', /light/i, 96)
} finally {
  server.kill('SIGTERM')
  await stopped
}
const answer = execFileSync('./qwen', ['run', '--model', 'moe', '--tokens', '20',
  'What is the capital of Japan? Answer in a single word.'], {encoding: 'utf8', timeout: 120000})
assert.match(answer, /Tokyo/)
console.log(answer.trim())
