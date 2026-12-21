import {readFileSync} from 'node:fs'
import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'),dir='research/affine-decode/'
const {sha256}=JSON.parse(read('research/uzu-early/sources.json'))
const prompts=JSON.parse(read('.cache/uzu/early/'+sha256+'.json'))
const chats=read(dir+'chats.jsonl').trim().split('\n').map(JSON.parse).filter(t=>t.arm==='old'&&t.index!=null)
const jobs=[{candidate:false},{candidate:true}]
for(const [i,t] of chats.entries())for(const j of [0,1])jobs.push({...t,candidate:!!((i+j)%2)})
const env=Object.fromEntries(Object.entries(process.env).filter(([k])=>!k.startsWith('LAB_')))
const p=spawn('.cache/affine-decode/pair',[],{stdio:['pipe','pipe','inherit'],env:{
  ...env,LAB_MLX:'.cache/bench001/mlx4',LAB_AFFINE_FAST:'1',LAB_AFFINE_OVERLAP:'1'}})
const done=new Promise(resolve=>p.once('exit',resolve))
for(const {candidate,index} of jobs){
  const q=prompts[index]??'Why is the sky blue?'
  const prompt='<|im_start|>user\n'+q+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
  p.stdin.write(JSON.stringify({prompt,limit:index==null?8:48,candidate})+'\n')
}
p.stdin.end()
let i=0
for await(const line of createInterface({input:p.stdout})){
  const t=JSON.parse(line),{candidate,index,tokens}=jobs[i++]
  assert(!t.error,t.error)
  if(index==null)continue
  assert.deepEqual(t.tokens,tokens)
  console.log(JSON.stringify({index,candidate,first:t.ttft_ms,ms:t.ms,gpu:t.gpu_ms,tokens:t.tokens}))
}
assert.equal(await done,0)
assert.equal(i,38)
