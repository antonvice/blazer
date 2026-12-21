// Untimed text mismatch check. Reproduce both scored hashes before classifying the difference.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {spawn,spawnSync} from 'node:child_process'
import {once} from 'node:events'
import {setTimeout as pause} from 'node:timers/promises'
import {resolve} from 'node:path'
const d=resolve('.cache/uzu'),dir='research/uzu-decode/',index=Number(process.argv[2])
const read=f=>readFileSync(f,'utf8'),sha=v=>createHash('sha256').update(v).digest('hex')
const rows=read(dir+'chats.jsonl').trim().split('\n').map(JSON.parse).filter(r=>r.index===index)
const {sha256}=JSON.parse(read(dir+'sources.json'))
const user=JSON.parse(read(d+'/decode/'+sha256+'.json'))[index],limit=rows[0].cap
const run=spawnSync(d+'/decode/next',[],{input:JSON.stringify({user,limit,batch:64})+'\n',encoding:'utf8',
  env:{...process.env,LAB_FFN:'7',LAB_PACKED_PREFILL:'1',LAB_ROW_REUSE:'15'}})
assert.equal(run.status,0,run.stderr)
const {text,tokens}=JSON.parse(run.stdout),lab=rows.find(r=>r.arm==='lab')
assert.equal(sha(text),lab.sha)
assert.equal(sha(JSON.stringify(tokens)),lab.tokens)
const server=spawn(d+'/0.7.5/mirai-aarch64-apple-darwin',['server','--model',d+'/split','--host','127.0.0.1','--port','18991','--no-prefix-cache','--seed','123'],{cwd:d})
const done=once(server,'exit')
let logs=''
for(const stream of [server.stdout,server.stderr])stream.on('data',c=>logs+=c)
try{
  for(let i=0;!logs.includes('Available at:');i++){
    assert(i<1200&&server.exitCode===null,logs.slice(-240))
    await pause(50)
  }
  const resp=await fetch('http://127.0.0.1:18991/v1/chat/completions',{method:'POST',headers:{'content-type':'application/json'},
    body:JSON.stringify({model:'uzu',messages:[{role:'user',content:user}],max_tokens:limit,temperature:0,enable_thinking:false}),signal:AbortSignal.timeout(180000)})
  assert(resp.ok)
  const raw=await resp.json(),stock=raw.choices[0].message.content
  assert.equal(sha(stock),rows.find(t=>t.arm==='uzu').sha)
  const a=Array.from(text),b=Array.from(stock)
  let i=0
  while(i<Math.min(a.length,b.length)&&a[i]===b[i])i++
  const suffix=t=>t.slice(i,i+4).map(x=>'U+'+x.codePointAt(0).toString(16).toUpperCase())
  console.log(JSON.stringify({index,limit,matchedBothHashes:true,commonCodepoints:i,lab:a.length,stock:b.length,
    labNext:suffix(a),stockNext:suffix(b),lastLabTokens:tokens.slice(-3)}))
}finally{
  if(server.exitCode===null)server.kill()
  await done
}
