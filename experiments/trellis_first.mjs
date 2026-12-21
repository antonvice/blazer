// Locate a BF16 or signed activation discrepancy without mixing in earlier token choices.
import {readdirSync,readFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const [task,pos]=process.argv.slice(2)
const base='.cache/uzu/force/',src=base+task+'/',out=base+'detail-'+task+'-'+pos+'/'
const files=readdirSync(src).filter(f=>/^\d/.test(f)).sort((a,b)=>parseInt(a)-parseInt(b))
const starts=files.filter(f=>f.endsWith('Lookup-token_ids'))
const prompt=readFileSync(src+starts[0]).length/4
const step=Math.max(0,Number(pos)-prompt+1),offset=step?0:Number(pos)
const slice=files.slice(files.indexOf(starts[step]),files.indexOf(starts[step+1]))
const norm=slice.flatMap((f,j)=>f.endsWith('Normalization-output')?[j]:[])
assert.equal(norm.length,65)
const trace=[]
for(let i=0;i<32;i++){
  const layer=slice.slice(norm[i*2]-1,norm[i*2+2]-1),act=layer.filter(f=>f.endsWith('-activations'))
  function compare(name,f){
    const q=name.endsWith('.q'),size=q?1:2
    const a=readFileSync(out+(i?i+'-':'')+name),b=readFileSync(src+f)
    const columns=b.length/size/(step?1:prompt)
    assert.equal(a.length%(columns*(q?1:4)),0,f)
    const n=a.length/(q?1:4)
    let first=null,bad=0
    for(let j=0;j<n;j++){
      let v=q?a[j]:a.readUInt32LE(j*4)
      if(!q)v=(v+32767+((v>>>16)&1))>>>16
      const k=j+columns*offset,u=q?b[k]:b.readUInt16LE(k*2)
      if(v!==u){bad++;first??={col:j%columns,t:Math.floor(k/columns),v,u}}
    }
    if(bad)trace.push({i,name,f,bad,first})
  }
  compare('embedding',layer[0]);compare('pre',layer[1])
  for(const [j,key] of ['in','out','up','down'].entries()){
    if(j===2)compare('post',slice[norm[2*i+1]])
    compare(key+'.q',act[j])
    const range=layer.slice(layer.indexOf(act[j]),j===3?undefined:layer.indexOf(act[j+1]))
    compare(key,range.findLast(f=>f.includes('GemmTrellis')))
    if(!j){
      if(i%4!==3){
        compare('conv',range.find(f=>/Scan-in_proj|Update-in_out/.test(f)))
        compare('delta',range.find(f=>/DeltaNet(Update-out|NormGate-in_out)/.test(f)))
      }else compare('attention',range.findLast(f=>/AttentionVector-output|AttentionMatrixCombine-o/.test(f)))
    }
    if(j===2)compare('swiglu',range.find(f=>f.includes('GatedActMul')))
  }
}
console.log(JSON.stringify({task,step,offset,trace:trace.slice(0,8)}))
