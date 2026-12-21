// No chat data enters selection. step_probe rotates independent contexts on each token.
import {spawnSync} from 'node:child_process'
import fs from 'node:fs'
import assert from 'node:assert/strict'
import {median} from './step_stats.mjs'
const [b,out,mode]=process.argv.slice(2),base='0002000'
const trials={
  '1002000':'RMS + SiLU, 1 head','2002000':'RMS + SiLU, 4 heads','0002010':'RMS + SiLU, AIR sum and rsqrt',
  '0012000':'Q5_K + residual, 1 row','0022000':'Q5_K + residual, 2 rows',
  '0102000':'gate/up, 8 lanes each','0202000':'gate/up, 16 lanes each',
  '0002100':'gate/up, 2 rows in 16 lanes','0002200':'gate/up, 2 rows in 32 lanes','0002001':'gate/up, 2 rows with AIR sum'
}
const group=c=>c[1]!=='0'||c[4]!=='0'||c[6]!=='0'?'gate + up':'output + residual'
const tasks=['explain','edit','extract','config']
const save=(name,data)=>fs.writeFileSync(out+'/'+name+'.json',JSON.stringify(data)+'\n')
function run(task,n,kind,choices){
  const dir=b+'/base/'+task,trace=kind==='check'
  const env={...process.env,DYLD_LIBRARY_PATH:fs.realpathSync(b+'/air')}
  delete env.LAB_STEP_TRACE
  if(trace)env.LAB_STEP_TRACE='1'
  const r=spawnSync(b+'/base/probe',['.cache/models/Qwen3.5-4B-Q4_K_M.gguf',n,kind,dir,...choices],
    {input:fs.readFileSync(dir+'/in'),encoding:'utf8',env,timeout:300000,maxBuffer:8<<20})
  fs.writeFileSync(dir+'/'+kind+'-'+choices.join('-')+'.log',r.stderr||'')
  assert(r.status===0&&!r.stderr.includes('LAB_AIR unavailable'),String(r.error||r.signal)+' '+r.stderr.slice(-500))
  const rows=r.stdout.trim().split('\n').map(x=>JSON.parse(x))
  assert.equal(rows.length,(n+1)*choices.length)
  if(!trace)return rows.filter(r=>r.i>2)
  const counts=Array(12).fill(0)
  for(const [,i] of r.stderr.matchAll(/STEP_HIT (\d+)/g))counts[+i]++
  const expected=Array(12).fill(0)
  for(const [i,v] of [...choices[0]].entries())if(+v){
    const ffn=i===1||i===4||i===6
    expected[i===6?11:2*i+Number(v)-1]=ffn?32*n+1:24*n
  }
  console.log(task,choices[0],counts.join(' '),Math.max(...rows.map(r=>r.relative_l2)))
  assert.deepEqual(counts,expected)
  return {task,choice:choices[0],counts,rows}
}
function measure(phase,names,codes){
  const rows=names.flatMap(task=>run(task,22,'screen',[base,...codes]))
  const control=rows.filter(r=>r.choice===base)
  assert.equal(control.length,40)
  const results=codes.map(code=>{
    const metric=group(code),values=rows.filter(r=>r.choice===code)
    assert.equal(values.length,40)
    const gains=values.map((r,i)=>{
      const a=control[i]
      assert.deepEqual([r.task,r.i,r.token],[a.task,a.i,a.token])
      assert(r.calls[metric]===a.calls[metric]&&r.calls[metric]===(metric==='gate + up'?32:24))
      return 100*(1-r.groups[metric]/a.groups[metric])
    })
    return {code,trial:trials[code],metric,saved:median(gains),wins:gains.filter(x=>x>0).length,
      byTask:[median(gains.slice(0,20)),median(gains.slice(20))]}
  })
  save(phase,{rows,results})
  console.table(results)
  return results
}
const entries=Object.keys(trials)
if(mode==='check'){
  const codes=['1112000','2222000','0002011','0002100','0002200']
  save('checks',codes.map(c=>run('explain',16,'check',[c])))
}else if(mode==='search'){
  const screen=[...measure('recurrent',tasks.slice(0,2),entries.slice(0,5)),
    ...measure('ffn',tasks.slice(0,2),entries.slice(5))]
  const best=a=>a.toSorted((x,y)=>y.saved-x.saved)[0]
  const picks=[screen.slice(0,3),screen.slice(3,5),screen.slice(5)].map(a=>best(a).code)
  const confirm=measure('confirm',tasks.slice(2),picks)
  const passed=confirm.filter(r=>r.saved>0&&r.wins>20&&screen.find(x=>x.code===r.code).saved>0)
  const merged=[...base].map((v,i)=>passed.find(r=>r.code[i]!==v)?.code[i]??v).join('')
  const winner=passed.length?merged:best(confirm).code
  save('choice',{winner,diagnostic:!passed.length,passed:passed.map(r=>r.code)})
  console.log({winner})
  save('parity',tasks.map(t=>run(t,16,'check',[winner])))
}else if(mode==='repeat'){
  // Frozen winner. Measure the whole decode step without group boundaries as well.
  const {winner}=JSON.parse(fs.readFileSync(out+'/choice.json'))
  const results={}
  for(const kind of ['time','screen']){
    const pairs=[]
    for(const task of tasks){
      const rows=run(task,26,kind,[base,winner])
      for(let i=3;i<=26;i++){
        const pair=rows.filter(r=>r.i===i)
        const a=pair.find(r=>r.choice===base),b=pair.find(r=>r.choice===winner)
        assert.equal(a.token,b.token)
        const time=r=>kind==='time'?r.ms:r.groups['output + residual']
        pairs.push({task,i,priorFirst:a.order===0,prior:time(a),candidate:time(b),saved:100*(1-time(b)/time(a))})
      }
    }
    const stat={saved:median(pairs.map(p=>p.saved)),wins:pairs.filter(p=>p.saved>0).length,
      order:[true,false].map(v=>median(pairs.filter(p=>p.priorFirst===v).map(p=>p.saved)))}
    results[kind]={stat,pairs}
    console.log(kind,stat)
  }
  save('repeat',results)
}else throw Error('Expected check, search or repeat')
