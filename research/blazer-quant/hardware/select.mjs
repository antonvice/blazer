// Sweep prices for decode time, keeping the same byte cap and a bounded reconstruction penalty.
import {allocate} from '../recipe.mjs'
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
import {pathToFileURL} from 'node:url'

const median=xs=>{
  assert(xs.length && xs.every(x=>Number.isFinite(x) && x>0))
  const s=xs.slice().sort((a,b)=>a-b)
  return (s[Math.floor((s.length-1)/2)] + s[Math.floor(s.length/2)])/2
}

export function tune(raw,budget,profile,chip) {
  assert(profile.chip && profile.chip===chip && profile.tokens===1, 'Profile device or workload mismatch')
  const passes=[{},{},{},{}], us={}
  for(const r of profile.runs){
    assert(passes[r.pass] && r.us.length===11)
    const time=median(r.us)
    for(const name of r.names){
      const t=passes[r.pass][name]??={}
      assert(t[r.type]===undefined, 'Duplicate timing')
      t[r.type]=time
    }
  }
  for(const [name,types] of Object.entries(passes[0])) {
    us[name]={}
    for(const type in types) us[name][type]=median(passes.map(p=>p[name]?.[type]))
  }
  const trials=[]
  let winner,base
  for(const factor of [0,.25,.5,1,2,4]){
    const lossPerUs=factor ? trials[0].error*factor/trials[0].time : 0
    const result=allocate(raw,budget,{us,lossPerUs})
    const cost=table=>Object.entries(result.choices).reduce((s,[name,type])=>s+table[name][type],0)
    const time=cost(us), error=result.loss-time*lossPerUs
    const totals=passes.map(cost)
    const changes=winner ? Object.keys(result.choices).filter(k=>base[k]!==result.choices[k]).length : 0
    const trial={factor,bytes:result.bytes,time,error,totals,changes}
    trials.push(trial)
    if (!factor) {
      base=result.choices
      winner={trial,result}
    } else if(error>trials[0].error*1.05) break
    else if(time<winner.trial.time && totals.every((t,i)=>t<trials[0].totals[i])) winner={trial,result}
  }
  return {chip,device:profile.device,trials,selected:winner.trial.factor,types:winner.result.types}
}

if(process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) {
  const [scores,cap,file,chip,report]=process.argv.slice(2)
  const {types,...result}=tune(readFileSync(scores,'utf8'),Number(cap),JSON.parse(readFileSync(file)),chip)
  writeFileSync(report,JSON.stringify(result,null,2)+'\n')
  console.log(types.join('\n'))
}
