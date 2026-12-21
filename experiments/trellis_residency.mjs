// Keep the order of the two scored engines fixed while adding or removing the old worker.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {median} from './step_stats.mjs'
const dir=process.argv[2]||'research/uzu-force',base=dir+'/resident'
const json=p=>JSON.parse(readFileSync(p))
const config=json(dir+'/config.json'),tasks=['guitar','sphere','circuit','facts','travel','ethics']
const trials=[]
for(const [round,n] of [2,3,3,2].entries()){
  const path=base+'/'+round
  if(process.argv.includes('--run')){
    const chats=json('.cache/uzu/chats.json')
    const data=JSON.stringify(Object.fromEntries(tasks.map(t=>[t,chats[t][0].content.trim()])))
    const sha256=createHash('sha256').update(data).digest('hex')
    const list=tasks.map((index,i)=>{
      const pair=(i+(round>=2))%2?['uzu','lab']:['lab','uzu']
      return {index,cap:16,first:pair[0],order:n===3?['prior',...pair]:undefined}
    })
    mkdirSync(path,{recursive:true})
    writeFileSync('.cache/uzu/'+(n===3?'force':'long')+'/'+sha256+'.json',data)
    writeFileSync(path+'/sources.json',JSON.stringify({sha256,list})+'\n')
    writeFileSync(path+'/config.json',JSON.stringify(n===3?config:config.lab)+'\n')
    execFileSync(process.execPath,['experiments/trellis_server.mjs',path,'long'],{stdio:'inherit'})
  }
  const rows=readFileSync(path+'/chats.jsonl','utf8').trim().split('\n').map(JSON.parse)
  assert.equal(rows.length,tasks.length*n)
  for(const r of rows)trials.push({...r,round,nWorkers:n})
}
const summary=[]
for(const arm of ['lab','uzu']){
  const results=trials.filter(r=>r.arm===arm)
  for(const t of tasks){
    const same=results.filter(r=>r.index===t)
    assert(same.length===4&&same.every(r=>r.sha===same[0].sha&&r.n===16))
  }
  for(const n of [2,3]){
    const g=results.filter(r=>r.nWorkers===n)
    summary.push({arm,nWorkers:n,requests:g.length,ttft:median(g.map(r=>r.ttft)),ms:median(g.map(r=>r.ms)),tps:median(g.map(r=>r.tps))})
  }
}
writeFileSync(base+'/summary.json',JSON.stringify(summary,null,2)+'\n')
console.table(summary)
