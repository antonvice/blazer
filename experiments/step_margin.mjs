import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const [d,out]=process.argv.slice(2)
const ref=JSON.parse(readFileSync('results/solo/profile.json')).plain.steps
const trials={}
const row=(choice,pos)=>{
  const bytes=readFileSync(d+'/'+choice+'/'+pos+'.f32')
  assert.equal(bytes.length,248320*4)
  return new Float32Array(bytes.buffer,bytes.byteOffset,248320)
}
for(const choice of ['0000000','0002000','0000010','0002010']){
  const log=readFileSync(d+'/'+choice+'/mojo-halt.log','utf8').split(/slot launch_slot_:[^\n]*processing task[^\n]*\n/).at(-1)
  const steps=[...log.matchAll(/SOLO_STEP (\[[0-9,-]+\])/g)].map(m=>JSON.parse(m[1]))
  assert.equal(steps.find(s=>s[3])[0],95)
  for(const [p,prompt,n,halted,id] of steps)if(!prompt && p<=258)
    assert.equal(id,ref.find(s=>s[0]===p)[4],'prefix differs before comparison')
  const records=[]
  for(const pos of [95,128,192,257,258]){
    const x=row(choice,pos),base=row('0000000',pos)
    let winner=-1,second=-1,e=0,norm=0,peak=0
    for(let i=0;i<x.length;i++){
      assert(Number.isFinite(x[i]))
      const diff=base[i]-x[i]
      e+=diff*diff
      peak=Math.max(peak,Math.abs(diff))
      norm+=base[i]*base[i]
      if(winner<0 || x[i]>x[winner]){second=winner;winner=i}
      else if(second<0||x[i]>x[second])second=i
    }
    assert.equal(winner,steps.find(s=>s[0]===pos+1)[4])
    records.push({pos,winner,second,top:x[winner],runnerUp:x[second],gap:x[winner]-x[second],
      peak,relative:Math.sqrt(e/norm)})
  }
  trials[choice]=records
  console.log(choice,records.at(-1))
}
writeFileSync(out+'/margin.json',JSON.stringify(trials,null,2)+'\n')
