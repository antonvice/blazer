// Verify the original byte range and every tensor descriptor, independent of the converter.
import {createReadStream,openSync,readSync,closeSync,statSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
function header(dir){
  const path='.cache/uzu/'+dir+'/model.safetensors'
  const fd=openSync(path,'r')
  function read(n){
    const b=Buffer.alloc(n)
    assert.equal(readSync(fd,b),n)
    return b
  }
  const start=8+Number(read(8).readBigUInt64LE())
  const h=JSON.parse(read(start-8))
  closeSync(fd)
  const {__metadata__,...tensors}=h
  return {path,start,tensors,bytes:statSync(path).size-start}
}
async function hash({path,start},n){
  const h=createHash('sha256')
  for await(const bytes of createReadStream(path,{start,end:start+n-1}))h.update(bytes)
  return h.digest('hex')
}
const a=header('v19'),b=header('split'),extra=248320*2560*2
for(const [name,t] of Object.entries(a.tensors)){
  assert.deepEqual(b.tensors[name.replace('decoder.embedding.embedding','decoder.embedding.output_embedding')],t)
}
assert.equal(b.bytes,a.bytes+extra)
assert.equal(Object.keys(b.tensors).length,Object.keys(a.tensors).length+1)
assert.deepEqual(b.tensors['decoder.embedding.input_embedding.weights'],{
  data_offsets:[a.bytes,b.bytes],dtype:'BF16',shape:[248320,2560]})
const sha=await hash(a,a.bytes)
assert.equal(await hash(b,a.bytes),sha)
console.log(JSON.stringify({tensors:Object.keys(a.tensors).length,bytes:a.bytes,sha,appended:extra}))
