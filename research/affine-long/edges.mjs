import {spawnSync} from 'node:child_process'
import {existsSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const d='.cache/affine-long/'
assert(!existsSync(d+'running'))
const prompt=JSON.parse(readFileSync(d+'1024.json')).prompt
const warm={prompt:'<|im_start|>user\nWhat is 6 times 7? Give only the number.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n',limit:8}
const cases=[warm,{prompt,limit:5},warm,{prompt:' a'.repeat(65536),limit:1025},
  {prompt:' a'.repeat(66561),limit:1},{prompt:'',limit:1},{prompt,limit:0},warm]
const env={...process.env,LAB_MLX:'.cache/bench001/mlx4'}
function run(control){
  const r=spawnSync(d+'worker',{env:control?{...env,LAB_LONG_CONTROL:'1'}:env,encoding:'utf8',
    input:cases.map(t=>JSON.stringify(t)+'\n').join('')})
  assert.equal(r.status,0,r.stderr)
  const rows=r.stdout.trim().split('\n').map(JSON.parse)
  assert.equal(rows.length,cases.length)
  assert.equal(rows[0].text.trim(),'42')
  assert.equal(rows[1].ids.length,1024)
  assert.equal(rows[1].tokens.length,5)
  for(const i of [2,7])assert.deepEqual(rows[i].tokens,rows[0].tokens)
  for(const i of [3,4,5,6])assert(rows[i].error)
  return rows
}
const a=run(true),b=run(false)
for(const [i,row] of b.entries()){
  assert.deepEqual(row.ids,a[i].ids)
  assert.equal(row.error,a[i].error)
  console.log(JSON.stringify({i,n:row.ids?.length,error:row.error,text:row.text,control:a[i].text}))
}
