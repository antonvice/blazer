import {readFileSync,readdirSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const refs=JSON.parse(readFileSync('research/uzu-lanes/trace-hashes.json'))
for(const r of refs){
  const d='.cache/uzu/early/'+r.task+'/',h=createHash('sha256')
  const files=readdirSync(d).filter(n=>/^\d+-/.test(n)).sort()
  assert.equal(files.length,r.buffers)
  let bytes=0
  for(const file of files){
    const b=readFileSync(d+file)
    h.update(file+'\0'+b.length+'\0').update(b)
    bytes+=b.length
  }
  assert.equal(bytes,r.bytes)
  assert.equal(h.digest('hex'),r.sha256)
  console.log(r.task,files.length,bytes)
}
writeFileSync('research/uzu-early/trace-hashes.json',JSON.stringify(refs,null,2)+'\n')
