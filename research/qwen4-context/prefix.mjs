// Real engine runs with a scripted mixture of repeated and one-off prompts.
import {readFileSync,writeFileSync} from 'node:fs'
import {spawnSync} from 'node:child_process'
import assert from 'node:assert/strict'
const prompts=JSON.parse(readFileSync('research/qwen4-long/chats.json'))
const keys='ABACDAEAFABGHAIABJBA'
const budget=Number(process.env.PREFIX_MIB??8)
assert(Number.isSafeInteger(budget)&&budget>0)
const chats=Array.from(keys,(key,i)=>[i+'-'+key,8,...prompts[key.charCodeAt(0)-65].slice(2)])
const file='.cache/q4ctx/repeat.json'
writeFileSync(file,JSON.stringify(chats))
const out=[]
for(const mode of ['0','1']){
  const env={...process.env,MODEL:'.cache/moe-io/granite.gguf',CONTEXT:'1024',CHATS:file,CACHE:'348',
    PREFIX_MIB:String(budget),BLAZER_PREFIX_NET:mode}
  const r=spawnSync('node',['research/qwen4-ssd/run.mjs','blazer','0',String(chats.length)],{env,encoding:'utf8'})
  console.log(r.stdout.split('\n')[0],mode)
  assert.equal(r.status,0,r.stderr.slice(-600))
  const dir=r.stdout.split('\n')[0]
  const data=readFileSync(dir+'/runs.jsonl','utf8').trim().split('\n').slice(1).map(JSON.parse)
  const logs=readFileSync(dir+'/blazer.log','utf8')
  const evictions=(logs.match(/choosing entry to remove/g)??[]).length
  const saved=data.map(v=>v.timings.cache_n)
  console.log('evictions',evictions,'cached tokens',saved.reduce((a,b)=>a+b,0),saved.join(','))
  assert(evictions>0 && data.length===chats.length)
  for(const v of data){
    if(mode==='1'){
      const base=out.find(row=>row.label===v.label)
      assert.equal(base.input,v.inputHash)
      if(base.hash!==v.outputHash)console.warn('Output change',v.label)
    }
    out.push({mode,label:v.label,limitMiB:+env.PREFIX_MIB,input:v.inputHash,tokens:v.input,cached:v.timings.cache_n,ttft:v.ttft,hash:v.outputHash})
  }
}
writeFileSync('research/qwen4-context/prefix'+budget+'.json',JSON.stringify(out,null,2)+'\n')
