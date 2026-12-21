// Compare BF16 boundaries on the common prefix, even when prefill tile sizes differ.
import {readFileSync,readdirSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const task=process.argv[3]||'guitar'
const base='.cache/uzu/next/',ref=base+(task==='guitar'?'uzu':'uzu-'+task)+'/',files=readdirSync(ref)
const layer=Number(process.argv[4]||0)
assert([0,1,2,3].includes(layer))
const dir=base+(process.argv[2]||'ours')+'/'+(layer?layer+'-':'')
const load=id=>readFileSync(ref+files.find(f=>Number(f.slice(0,3))===id))
const hash=a=>createHash('sha256').update(a).digest('hex')
const lab=JSON.parse(readFileSync(base+(process.argv[2]||'lab')+'.json'))
const ids=lab.ids
const input=load(0)
assert.deepEqual(ids,Array.from({length:input.length/4},(_,i)=>input.readInt32LE(i*4)))
const trace=[]
const block=i=>load(i+33*layer)
function compare(name,id,cols){
  const src=readFileSync(dir+name),dst=block(id),q=name.endsWith('.q')
  const n=src.length/(q?1:4),b=Buffer.alloc(n*(q?1:2))
  assert(n<=cols*ids.length&&n%cols===0&&dst.length===ids.length*cols*(q?1:2))
  let first=null,count=0
  for(let j=0;j<n;j++){
    let a=q?src.readInt8(j):src.readUInt32LE(j*4)
    if(!q)a=((a+32767+((a>>>16)&1))>>>16)
    if(q)b.writeInt8(a,j)
    else b.writeUInt16LE(a,2*j)
    const u=q?dst.readInt8(j):dst.readUInt16LE(j*2)
    if(a!==u){
      count++
      first??={token:Math.floor(j/cols),channel:j%cols,ourBits:a,uzuBits:u}
    }
  }
  trace.push({name:layer&&name==='embedding'?'residual':name,id:id+33*layer,n,count,first,ours:hash(b),uzu:hash(dst.subarray(0,b.length))})
}
const mixer=layer===3?[['in',6,10240],['attention',13,4096]]:
  [['in',6,12352],['conv',8,12352],['delta',16,4096]]
for(const spec of [['embedding',1,2560],['pre',2,2560],['in.q',3,2560],...mixer])compare(...spec)
for(const [name,id,n] of [['out.q',17,4096],['out',21,2560],['post',23,2560],['up.q',24,2560],
  ['up',27,18432],['down.q',29,9216],['down',33,2560]])compare(name,layer===3?id-3:id,n)
const scales=block(5),groups=block(4),q=readFileSync(dir+'in.q'),meta=readFileSync(dir+'in.meta')
let matchedScales=0,matchedSums=0
for(let t=0;t<q.length/2560;t++){
  if(scales.readFloatLE(t*4)===meta.readFloatLE(t*8))matchedScales++
  for(let g=0;g<4;g++){
    let s=0
    for(let j=g;j<2560;j+=4)s+=q.readInt8(t*2560+j)
    if(s===groups.readFloatLE(16*t+4*g))matchedSums++
  }
}
let state=null
if(layer<3&&q.length===ids.length*2560){
  const a=readFileSync(dir+'state'),b=block(14)
  assert.equal(a.length,b.length)
  let max=0,err=0,n=0
  for(let j=0;j<a.length;j+=4){
    const d=Math.abs(a.readFloatLE(j)-b.readFloatLE(j))
    if(d!==0)n++
    max=Math.max(d,max);err+=d*d
  }
  state={n,values:a.length/4,max,rms:Math.sqrt(err*4/a.length)}
}
let query=null
if(layer===3){
  const raw=readFileSync(dir+'query'),n=ids.length
  if(raw.length===260*n*16){
    const codes=block(7),scales=block(8)
    assert.equal(codes.length,n*4096)
    assert.equal(scales.length,n*32)
    let badCodes=0,badScales=0
    for(let t=0;t<n;t++)for(let h=0;h<16;h++){
      const pos=(t*16+h)*260,ref=h*n+t
      if(raw.readUInt32LE(pos+256)!==scales.readUInt16LE(ref*2)*65536)badScales++
      for(let i=0;i<256;i++)if(raw[pos+i]!==codes[ref*256+i])badCodes++
    }
    query={codes:codes.length,scales:n*16,badCodes,badScales}
  }
}
const text=JSON.parse(readFileSync(ref+'response.json')).choices[0].message.content
const stock=readFileSync('research/uzu/chats.jsonl','utf8').trim().split('\n').map(JSON.parse).find(r=>r.task===task&&r.arm==='uzu')
assert(stock)
console.log(JSON.stringify({task,layer,ids,traceReplyMatchesRelease:hash(text)===stock.sha,labReplyMatchesRelease:lab.tokens.length===16?hash(lab.text)===stock.sha:null,matchedScales,matchedSums,state,query,trace},null,2))
