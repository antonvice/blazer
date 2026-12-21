// Partial-only, one-cell state from the pinned Qwen build.
import assert from 'node:assert/strict'
export function state(b,width=2) {
  assert.equal(b.readUInt32LE(4),0) // slot
  assert.equal(b.readUInt32LE(8),1) // one recurrent cell
  assert.equal(b.readUInt32LE(16),0)
  const pending=b.readUInt32LE(20) // replay mode, including rollback
  assert(pending<=width)
  assert.equal(b.readUInt32LE(24),0) // untransposed
  assert.equal(b.readUInt32LE(28),32)
  const metadata=[b.subarray(0,32)], tensors=[]
  let offset=32
  // R and S rows have a type and byte count. The 24 replay triples
  // (key, value, gate/beta) have the S type and only a byte count.
  for(let i=0;i<48+3*24;i++){
    const header=i<48 ? 12 : 8
    if(i<48) assert.equal(b.readUInt32LE(offset),0) // GGML_TYPE_F32
    const bytes=Number(b.readBigUInt64LE(offset+header-8))
    assert.equal(bytes,i<24?32768*(3+width):i<48?2097152:width*[8192,16384,256][i%3])
    metadata.push(b.subarray(offset,offset+header))
    offset+=header
    tensors.push(b.subarray(offset,offset+bytes))
    offset+=bytes
  }
  assert.equal(offset,b.length)
  return {header:Buffer.concat(metadata),floats:Buffer.concat(tensors),pos:b.readUInt32LE(12),pending}
}
export function metrics(a,b,logits) {
  assert(a.length===b.length && a.length%4===0)
  const x=new Float32Array(a.buffer,a.byteOffset,a.length/4), y=new Float32Array(b.buffer,b.byteOffset,b.length/4)
  let peak=0,err=0,norm=0,ix=0,iy=0
  for(let i=0;i<x.length;i++) {
    const diff=x[i]-y[i]
    peak=Math.max(peak,Math.abs(diff))
    err+=diff*diff
    norm+=x[i]*x[i]
    if(x[i]>x[ix]) ix=i
    if(y[i]>y[iy]) iy=i
  }
  assert(Number.isFinite(err) && Number.isFinite(norm) && norm>0)
  if(logits) assert.equal(x.length,248320)
  return {count:x.length,peak,relative_l2:Math.sqrt(err/norm),...(logits?{greedy:[ix,iy]}:{})}
}
