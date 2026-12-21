// Fresh processes, warm filesystem. Both arms build the SME gate/up layout.
import {spawnSync} from 'node:child_process'
import assert from 'node:assert/strict'
const prompt=JSON.stringify({user:'Explain why wet roads look shiny.',limit:4,batch:32})+'\n'
const env={...process.env,LAB_KV8:'1',LAB_SME:'1'}
for(const k of ['LAB_UNPACK','LAB_UNPACK_CHECK','LAB_QTIP','LAB_QTIP_CHECK'])delete env[k]
let tokens
for(let round=0;round<5;round++){
  for(const mojo of round%2?[true,false]:[false,true]){
    const start=performance.now()
    const {status,stdout,stderr}=spawnSync('.cache/uzu/qwen-s',[],{
      env:mojo?{...env,LAB_UNPACK:'1'}:env,input:prompt,encoding:'utf8'})
    const processMs=performance.now()-start
    assert.equal(status,0,stderr)
    const r=JSON.parse(stdout)
    assert(r.sme_tiles>0&&r.tokens.length===4)
    tokens??=r.tokens
    assert.deepEqual(r.tokens,tokens)
    const [,sec,gb]=stderr.match(/Ready in ([.\d]+) s, ([.\d]+) GB/)
    console.log(JSON.stringify({round,mojo,loadMs:1000*Number(sec),allocatedGB:Number(gb),
      firstMs:r.ttft_ms,processMs,tokens}))
  }
}
