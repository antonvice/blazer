// Use the frozen workers one at a time. Reverse the prompts on the return leg.
import {spawnSync} from 'node:child_process'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const dir=process.argv[2],d='.cache/uzu/decode'
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const known=new Map()
const tasks=['sphere','facts','circuit','travel','ethics','guitar']
const profile=process.argv.includes('--profile')
const order=profile?['prior','lab']:['prior','lab','lab','prior']
for(const [pass,arm] of order.entries()){
  const lab=arm==='lab'
  const cases=profile?[24,32,35,24,32,35,24,32,35,24,32,35].map(n=>({prompt:' foo'.repeat(n),limit:3})):
    (pass<2?tasks:tasks.toReversed()).map(t=>({user:chats[t][0].content.trim(),limit:24}))
  const input=[{user:'Why is the sky blue?',limit:8},...cases].map(q=>JSON.stringify({...q,batch:64})).join('\n')+'\n'
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_')))
  const proc=spawnSync(d+(lab?'/next':'/old/qwen-s'),[],{input,encoding:'utf8',
    env:{...env,LAB_FFN:'7',LAB_PACKED_PREFILL:'1',...lab&&{LAB_ROW_REUSE:process.env.LAB_ROW_REUSE||'15'},...profile&&{LAB_STAGES:'1'}}})
  assert.equal(proc.status,0,proc.stderr)
  const rows=proc.stdout.trim().split('\n').slice(1).map(JSON.parse)
  assert.equal(rows.length,cases.length)
  for(const t of rows){
    assert(!t.error,t.error)
    const key=t.ids.join()
    if(!known.has(key))known.set(key,t.tokens)
    assert.deepEqual(t.tokens,known.get(key))
  }
  if(profile){
    const lines=proc.stderr.split('\n').filter(l=>l.startsWith('{')).slice(8)
    assert.equal(lines.length,36)
    writeFileSync(dir+'/stages-'+arm+'.jsonl',lines.join('\n')+'\n')
  }else for(let [i,{tokens,prompt_tokens,ms,gpu_ms,ttft_ms}] of rows.entries())
    console.log(JSON.stringify({arm,pass,task:pass<2?tasks[i]:tasks.at(-1-i),tokens,prompt_tokens,ms,gpu_ms,ttft_ms}))
}
