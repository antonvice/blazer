import fs from 'node:fs'
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {state,metrics} from './replay_state.mjs'
const [root,file]=process.argv.slice(2)
const read=f=>['control','off'].map(arm=>fs.readFileSync(root+'/'+arm+'/'+f))
const hash=b=>createHash('sha256').update(b).digest('hex')
const outputs=read('mtp3-smart-q4.jsonl').map(b=>b.toString().trim().split('\n').map(JSON.parse))
const replies=outputs.map(rows=>rows.map(r=>[r.task,r.output_tokens,hash(r.text),r.timings.draft_n_accepted]))
assert.deepEqual(replies[0],replies[1])
assert.deepEqual(replies[0].map(r=>r.slice(0,2)),[['rivers',64],['dinner',64]])
const positions=read('mtp3-smart-q4.log').map(b=>[...b.toString().matchAll(/LAB_STOP_CHECK (\d+) (\d+) (\d+)/g)].map(m=>m.slice(1).map(Number)))
assert.equal(positions[0][1][1],positions[1][1][1])
assert.equal(positions[0][1][2]-positions[0][0][2],11)
assert.equal(positions[1][1][2],positions[1][0][2])
const snapshots=[1,12].map(i=>{
  const raw=read('after-'+i+'.state'), parsed=raw.map(b=>state(b,4))
  const logits=metrics(...read('after-'+i+'.f32'),true)
  const recurrent=metrics(...parsed.map(x=>x.floats),false)
  assert(raw[0].equals(raw[1]) && logits.peak===0)
  return {i,position:parsed[0].pos,logits,recurrent,hash:hash(raw[0])}
})
fs.writeFileSync(file,JSON.stringify({replies,positions,snapshots},null,2)+'\n')
console.log('Target logits, state and next request matched')
