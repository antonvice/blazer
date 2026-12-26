// One process per input. Never run a second worker until the previous one exits.
import {execFileSync,spawnSync} from 'node:child_process'
import {appendFileSync,readFileSync,openSync,closeSync,unlinkSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const d='.cache/affine-long/', model='.cache/bench001/mlx4', read=f=>readFileSync(f,'utf8')
const sha=s=>createHash('sha256').update(s).digest('hex')
const manifest=JSON.parse(read(d+'sources.json')).prompts
const [file,...jobs]=process.argv.slice(2)
const pressure=()=>+execFileSync('sysctl',['-n','kern.memorystatus_vm_pressure_level'])
const warm={prompt:'<|im_start|>user\nExplain caches.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',limit:6}
const workers={mlx:['.cache/bench001/lm/bin/python','research/v0.01/mlx_worker.py',model],mojo:[d+'worker'],old:['.cache/affine-smart/late/worker'],control:[d+'worker']}
for(const arm of ['flash','panel','strip','compact','adaptive']) workers[arm]=['.cache/affine-flash/worker']
for(const arm of ['base','tuned']) workers[arm]=['.cache/affine-recurrent/worker']
const lock=d+'running'
closeSync(openSync(lock,'wx'))
try {
 for(const job of jobs){
  const [arm,len]=job.split('/'), n=+len, req=JSON.parse(read(d+n+'.json'))
  assert.equal(sha(req.prompt),manifest[n].text)
  const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_')))
  env.HF_HUB_OFFLINE=env.TRANSFORMERS_OFFLINE='1'
  if(arm!=='mlx'){env.LAB_MLX=model;env.LAB_PROGRESS='1'}
  if(arm==='control')env.LAB_LONG_CONTROL='1'
  if(arm==='panel')env.LAB_NO_FLASH='1'
  if(['flash','panel','base','tuned','compact','adaptive'].includes(arm))env.LAB_PANEL='1'
  if(arm==='compact')env.LAB_COMPACT='1'
  if(arm==='adaptive')env.LAB_COMPACT='auto'
  if(arm==='tuned')env.LAB_TUNED='1'
  const start=Date.now()
  while(pressure()!==1)await new Promise(resolve=>setTimeout(resolve,10000))
  const power=+String(execFileSync('pmset',['-g'])).match(/lowpowermode\s+(\d)/)[1]
  const begin=Date.now()
  console.log(new Date().toISOString(),job,'starting')
  const path=d+arm+'-'+n+'-'+begin+'.log',log=openSync(path,'w')
  const r=spawnSync('/usr/bin/time',['-l',...workers[arm]],{env,encoding:'utf8',stdio:['pipe','pipe',log],
    maxBuffer:8<<20,input:[warm,req].map(x=>JSON.stringify(x)+'\n').join('')})
  closeSync(log)
  const end=Date.now(),after=pressure()
  const stderr=read(path)
  assert.equal(r.status,0,r.error?.message??stderr)
  const [w,t]=r.stdout.trim().split('\n').map(JSON.parse)
  assert(!w.error&&!t.error,w.error??t.error)
  const ids=sha(JSON.stringify(t.ids))
  assert.equal(t.ids.length,n)
  assert.equal(ids,manifest[n].ids,'input token mismatch')
  const peak=+stderr.match(/(\d+)\s+peak memory footprint/)[1]
  const progress=[...stderr.matchAll(/^(\d+)\/(\d+) ([\d.]+)s$/gm)].filter(m=>+m[2]===n).map(m=>[+m[1],+m[3]])
  const row={arm,n,ids,limit:req.limit,begin,end,wait:begin-start,power,after,peak,first:t.ttft_ms,ms:t.ms,
    gpu:t.gpu_ms,mtp:t.mtp,tokens:t.tokens,text:t.text,progress}
  appendFileSync(file,JSON.stringify(row)+'\n')
  console.log(job,(row.first/1000).toFixed(3)+'s',Math.round(1000*n/row.first)+' in/s',row.tokens.length+' out',(peak/1e9).toFixed(2)+'GB',row.text.slice(0,92))
 }
} finally {unlinkSync(lock)}
