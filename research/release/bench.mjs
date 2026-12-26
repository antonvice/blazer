// Run one local server at a time. No arguments only validates the new panel.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {once} from 'node:events'
import {createServer} from 'node:net'
import {spawn, spawnSync} from 'node:child_process'
import {createInterface} from 'node:readline'
import {setTimeout as sleep} from 'node:timers/promises'
import {Readable} from 'node:stream'

const load = path => JSON.parse(readFileSync(new URL(path,import.meta.url),'utf8'))
const panel = load('chats.json')
const prior = new Set(load('../qwen4-scheduler/chats.json').flat())
assert.equal(panel.length,30)
assert.equal(new Set(panel.map(x=>x[0])).size,30)
assert.equal(new Set(panel.map(x=>x[2])).size,30)
for (const [name,cap,prompt] of panel) assert(name && [128,256,512].includes(cap) && prompt && !prior.has(prompt))
const mock = process.argv[2] === '--self-test'
const [mode,tag,exe,...args] = mock ?
  ['--run','synthetic',process.execPath,fileURLToPath(new URL('stub.mjs',import.meta.url))] : process.argv.slice(2)
const docs = mode === '--docs'
const trials = docs ? [4096,16384].map(n => ['Docs '+n,128,readFileSync('.cache/affine-long/'+n+'.txt','utf8')]) : panel
if (!mode) {
  console.log('30 distinct scripted chats. No server started.')
  process.exit()
}
assert((mode==='--run' || docs) && /^[\w-]+$/.test(tag) && exe && existsSync(exe), 'Use --run TAG EXECUTABLE [local server arguments]')
assert(!args.some(a=>/^--?(host|port)(=|$)/.test(a)), 'The runner assigns a loopback port')
const monitor = '.cache/release/memory'
assert(existsSync(monitor),'Build the Mac process monitor first')
if (!mock) {
  const ps = spawnSync('ps',['-axo','comm='],{encoding:'utf8'})
  assert(ps.status===0 && !/(^|\/)llama-(server|cli)\s*$/m.test(ps.stdout),'Check for other inference workers')
}
const tmp = createServer().listen(0,'127.0.0.1')
await once(tmp,'listening')
const port = tmp.address().port
await new Promise(resolve=>tmp.close(resolve))
const url = 'http://127.0.0.1:'+port
mkdirSync('.cache/release',{recursive:true})
const dir = mkdtempSync('.cache/release/'+tag+'-')
console.log(dir)
args.push('--port', String(port))
writeFileSync(dir+'/args.json',JSON.stringify([exe,...args]))
const start = performance.now()
const child = spawn(exe,args,{stdio:['ignore','ignore','pipe']})
const stopped = once(child,'exit')
child.stderr.on('data',b=>appendFileSync(dir+'/server.log',b))
const sampler = spawn(monitor,[String(child.pid),'--swap'])
let peak=0, rss=0, pressure=0, reads=0, ready=false, swap, initialSwap
createInterface({input:sampler.stdout}).on('line',line=>{
  const [resident,foot,,io,level,used] = line.split(' ').map(Number)
  initialSwap ??= used
  swap=used
  peak=Math.max(foot,peak)
  rss=Math.max(resident,rss)
  reads=io
  pressure=Math.max(pressure,level)
  if (!mock && pressure>=4) child.kill('SIGTERM')
})
const digest = s => createHash('sha256').update(s).digest('hex')
async function chat([label,cap,content]) {
  const begin=performance.now(), initial=reads, startSwap=swap
  const r=await fetch(url+'/v1/chat/completions',{method:'POST',headers:{'Content-Type':'application/json'},
    body:JSON.stringify({messages:[{role:'user',content}],stream:true,temperature:0,max_tokens:cap,
      chat_template_kwargs:{enable_thinking:false},cache_prompt:false,stream_options:{include_usage:true}}),
    signal:AbortSignal.timeout(docs?1800000:600000)})
  assert(r.ok,'HTTP '+r.status)
  let first,last,answer='',usage,done=false
  for await (const s of createInterface({input:Readable.fromWeb(r.body)})) {
    if (!s.startsWith('data:')) continue
    const data=s.slice(5).trim()
    if (data==='[DONE]') {done=true;continue}
    const row=JSON.parse(data)
    assert(!row.error)
    usage=row.usage??usage
    const token=row.choices?.[0]?.delta?.content
    if (!token) continue
    last=performance.now()
    first??=last
    answer+=token
  }
  assert(done && answer && usage?.completion_tokens && (usage.prompt_tokens_details?.cached_tokens??0)===0)
  return {label,cap,inputHash:digest(content),outputHash:digest(answer),input:usage.prompt_tokens,
    output:usage.completion_tokens,firstMs:first-begin,ms:performance.now()-begin,
    tps:last>first?(usage.completion_tokens-1)*1000/(last-first):null,
    peakBytes:peak,peakRSS:rss,pressure,readBytes:reads-initial,swapDelta:swap-startSwap,
    ...(docs && {retrieved:/httplib/i.test(answer) && /nlohmann/i.test(answer)})}
}
try {
  while (!await fetch(url+'/health').then(r=>r.ok,()=>false)) {
    assert(child.exitCode==null && !child.signalCode && performance.now()-start<240000,'Check '+dir+'/server.log')
    await sleep(100)
  }
  const loadMs=performance.now()-start
  for (let i=0; !peak && sampler.exitCode==null && i<100; ++i) await sleep(25)
  assert(peak>0 && Number.isFinite(swap),'Missing Mac process sample')
  writeFileSync(dir+'/load.json',JSON.stringify({ms:loadMs,peakBytes:peak,peakRSS:rss,pressure,swapDelta:swap-initialSwap}))
  await chat(['Warmup',4,'Name a fruit.'])
  ready=true
  for (const entry of trials) {
    peak=rss=pressure=0
    const result=await chat(entry)
    assert(result.peakBytes>0 && (mock || result.pressure<4))
    if (mock) assert(result.outputHash===digest('onetwo') && result.tps>0)
    appendFileSync(dir+'/requests.jsonl',JSON.stringify(result)+'\n')
    console.log(result.label, Math.round(result.firstMs),'ms',result.tps?.toFixed(2),'tok/s')
  }
} finally {
  if (child.exitCode==null && !child.signalCode) child.kill('SIGTERM')
  const timer = setTimeout(()=>child.kill('SIGKILL'),15000)
  const [code,signal] = await stopped
  clearTimeout(timer)
  sampler.kill()
  if (ready) assert(code===0 || signal==='SIGTERM','Unclean exit')
}
