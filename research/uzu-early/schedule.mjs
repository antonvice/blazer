// One worker per launch. Compare scheduling alone on known development chats.
import assert from 'node:assert/strict'
import {spawnSync} from 'node:child_process'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
const dir='.cache/uzu/early'
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const env={...Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_'))),
  LAB_PACKED_PREFILL:'1',LAB_FFN:'7',LAB_ROW_REUSE:'15',LAB_LAYERED:'1'}
const sha=a=>createHash('sha256').update(JSON.stringify(a)).digest('hex')
function run(bin,settings,inputs){
  return spawnSync(dir+'/'+bin,[],{env:{...env,...settings},encoding:'utf8',
    input:inputs.map(t=>JSON.stringify(t)).join('\n')+'\n'})
}
function check(bin,settings,inputs){
  const r=run(bin,settings,inputs)
  assert.equal(r.status,0,r.stderr)
  const rows=r.stdout.trim().split('\n').map(JSON.parse)
  assert.equal(rows.length,inputs.length)
  for(const [i,row] of rows.entries()){
    assert(!row.error,row.error)
    const after=+(settings.LAB_SUBMIT_AFTER??0)
    if(!after){assert.equal(row.submission,undefined);continue}
    const {steps,gap_ms,fast_projections}=row.submission
    assert.equal(row.submission.after,after)
    assert.equal(fast_projections,false)
    assert.equal(steps,row.tokens.length-(row.tokens.length===inputs[i].limit?1:0))
    assert(Number.isFinite(gap_ms))
  }
  return rows
}
if(process.argv.includes('check')){
  const bad=run('next',{LAB_SUBMIT_AFTER:'3'},[])
  assert.notEqual(bad.status,0)
  assert.match(bad.stderr,/LAB_SUBMIT_AFTER must be/)
  const tasks=[{prompt:'Write',limit:1},{prompt:'Write',limit:4},{user:'How are you?',limit:4},
    {prompt:' blue'.repeat(33),batch:32,limit:4,session:'tail'},
    {prompt:' blue'.repeat(33),batch:32,limit:4,session:'tail'}].map(t=>({...t,audit:true}))
  const base=check('old/qwen-s',{},tasks)
  for(const schedule of [null,'0','1','2']){
    const out=check('next',schedule?{LAB_SUBMIT_AFTER:schedule}:{},tasks)
    for(const [i,t] of out.entries()){
      for(const key of ['ids','audit','tokens','cached_tokens'])assert.deepEqual(t[key],base[i][key])
      assert.equal(t.audit.length,57)
    }
    assert.equal(out.at(-1).cached_tokens,33)
    console.log(JSON.stringify({schedule:schedule??'default',cases:out.length,steps:out.map(r=>r.submission?.steps??0),cache:out.at(-1).cached_tokens}))
  }
}else{
  const keys=['sphere','guitar','circuit','facts','ethics','heating']
  const seen=new Map()
  for(const [block,order] of ['012','120','201','210','102','021'].entries()){
    const names=block%2?keys.toReversed():keys
    for(const k of order){
      const begin=Date.now(),tasks=names.map(t=>({user:chats[t][0].content,limit:32}))
      const rows=check('next',{LAB_SUBMIT_AFTER:k},[{user:'Why is water wet?',limit:8},...tasks]).slice(1)
      const end=Date.now()
      for(const [i,r] of rows.entries()){
        const key=names[i],hash=sha([r.ids,r.tokens])
        if(!seen.has(key))seen.set(key,hash)
        assert.equal(seen.get(key),hash)
        console.log(JSON.stringify({block,after:+k,key,begin,end,n:r.tokens.length,hash,ms:r.ms,
          first:r.ttft_ms,gpu:r.gpu_ms,gap:r.submission?.gap_ms??0}))
      }
    }
  }
}
