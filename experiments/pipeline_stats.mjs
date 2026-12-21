// One comparison is the same prompt and round, including first text and stream completion.
import fs from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const [base,out] = process.argv.slice(2)
const partial=process.argv.includes('--partial')
const read=file=>fs.readFileSync(base+'/'+file,'utf8')
const median=a=>{
  const v=a.toSorted((a,b)=>a-b)
  assert(v.length && v.every(Number.isFinite))
  return (v[(v.length-1)>>1]+v[v.length>>1])/2
}
const sets={
  sample:[24,'native-q4','gpu-q4'],
  pipe:[24,'gpu-q4','async-q4'],
  validate:[32,'native-q4','async-q4'],
  speculate:[24,'mtp1-small-q4','mtp1-gpu-q4'],
  final:[32,'native-q4','async-q4'],
  overlap:[32,'native-q4','async-q4'],
  longer:[64,'native-q4','async-q4']
}
const all=[], summary={}, inputs={}, evidence=[]
for(const [test,[cap,baseArm,candidate]] of Object.entries(sets)){
  if(partial && !fs.existsSync(base+'/'+test+'/requests.jsonl')) continue
  const tasks=JSON.parse(read(test+'/prompts.json'))
  inputs[test]=tasks
  assert.equal(Object.keys(tasks).length,4)
  const rows=read(test+'/requests.jsonl').trim().split('\n').map(JSON.parse)
  const arms=['stock-q4',baseArm,candidate]
  assert.equal(rows.length,36)
  for(const row of rows){
    assert(row.finish==='length' && row.output_tokens===cap)
    assert(row.prompt_length_match && tasks[row.task].tokens.length===row.prompt_tokens && row.timings.cache_n===0)
    assert(row.text.length && createHash('sha256').update(row.text).digest('hex')===row.sha256)
    assert(row.ms>row.ttft_ms && row.ttft_ms>0 && Math.abs((cap-1)*1000/(row.ms-row.ttft_ms)-row.decode_tps)<1e-7)
    assert([1,2,3].includes(row.round) && arms.includes(row.arm))
    if(row.arm.startsWith('mtp')) assert(row.timings.draft_n>0 && row.timings.draft_n_accepted<=row.timings.draft_n)
    all.push({...row,test})
  }
  for(const task of Object.keys(tasks)) {
    const group=rows.filter(r=>r.task===task)
    for(let i=0;i<3;i++) assert.deepEqual(group.filter((_,j)=>j%3===i).map(r=>r.arm).sort(),arms.toSorted())
  }
  const data=Object.groupBy(rows,r=>r.arm)
  const record={cap,arms:{}}
  const key=r=>r.round+'-'+r.task
  const reference=data['stock-q4']
  assert.equal(new Set(reference.map(key)).size,12)
  for(const arm of arms){
    const a=data[arm]
    assert.deepEqual(a.map(key),reference.map(key))
    const log=read(test+'/'+arm+'.log')
    const markers=log.split('\n').filter(l=>/LAB_(GPU_GREEDY|PIPE_PAIR|MV_EXT|EMPTY_VIEW|SNAPSHOT)|device argmax attached/.test(l))
    evidence.push(test+' / '+arm,...markers)
    if(arm.includes('gpu') || arm==='async-q4'){
      assert(log.includes('device argmax attached and parked on 1 slot'))
      assert.equal(markers.filter(m=>m.includes('LAB_GPU_GREEDY')).length,13)
    }
    if(arm==='async-q4'){
      const flags=Array.from(log.matchAll(/LAB_PIPE_PAIR pos=(\d+) first=(\d+) early=(\d)/g))
      assert.equal(flags.length,3+12*Math.floor((cap-1)/2))
      const measured=flags.slice(3)
      const expected=a.flatMap(r=>Array.from({length:Math.floor((cap-1)/2)},(_,i)=>r.prompt_tokens+1+2*i))
      assert.deepEqual(measured.map(m=>Number(m[1])),expected)
      record.pairs_submitted=measured.length
      if(test!=='pipe') record.in_flight=measured.filter(m=>m[3]==='1').length
      if(test==='final') assert(log.includes('LAB_SNAPSHOT'))
      if(test==='overlap'||test==='longer') {
        assert(log.includes('LAB_SNAPSHOT') && log.includes('LAB_EMPTY_VIEW'))
        assert(record.in_flight>0)
      }
    }
    if(arm==='mtp1-gpu-q4') assert(log.includes('LAB_MV_EXT active n=2'))
    const stats=record.arms[arm]={ttft_ms:median(a.map(r=>r.ttft_ms)),tps:median(a.map(r=>r.decode_tps)),
      ms:median(a.map(r=>r.ms)),drafts:a.reduce((n,r)=>n+(r.timings.draft_n||0),0),
      accepted:a.reduce((n,r)=>n+(r.timings.draft_n_accepted||0),0),vs:{}}
    for(const ref of arms.slice(0,arms.indexOf(arm))){
      const pairs=a.map((r,i)=>({task:r.task,round:r.round,match:r.sha256===data[ref][i].sha256,
        time:100*(r.ms/data[ref][i].ms-1),first:100*(r.ttft_ms/data[ref][i].ttft_ms-1),
        tps:100*(r.decode_tps/data[ref][i].decode_tps-1)}))
      const time=median(pairs.map(p=>p.time))
      const wins=pairs.filter(p=>p.time<0).length, matches=pairs.filter(p=>p.match).length
      const tasks=Object.fromEntries(Object.entries(Object.groupBy(pairs,p=>p.task)).map(([task,l])=>[task,median(l.map(p=>p.time))]))
      stats.vs[ref]={time,wins,matches,tasks,tps:median(pairs.map(p=>p.tps)),first:median(pairs.map(p=>p.first)),
        pass:wins>=10 && matches===12 && Object.values(tasks).every(x=>x<0),pairs}
      console.log(test,arm,ref,time.toFixed(2)+'%',wins+'/12',matches,'matches',record.in_flight??'-')
    }
  }
  summary[test]=record
}
if(inputs.overlap) assert.deepEqual(inputs.overlap,inputs.final)
if(inputs.longer) assert.deepEqual(inputs.longer,inputs.sample)
fs.mkdirSync(out,{recursive:true})
for(const [name,v] of Object.entries({summary,inputs})) fs.writeFileSync(out+'/'+name+'.json',JSON.stringify(v,null,2)+'\n')
fs.writeFileSync(out+'/requests.jsonl',all.map(r=>JSON.stringify(r)+'\n').join(''))
fs.writeFileSync(out+'/backend.txt',evidence.join('\n')+'\n')
console.log('Checked',all.length,'requests')
