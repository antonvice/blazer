// Arguments are the development triplet, tuned rerun and untouched prompt suite.
import assert from 'node:assert/strict'
import {readFileSync, writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {execFileSync} from 'node:child_process'
const root='research/qwen4-ssd/'
const [dev,rerun,holdout]=process.argv.slice(2)
const rows=[]
for(const [d,set] of [[dev,'development'],[rerun,'development'],[holdout,'holdout']]){
  const lines=readFileSync(d+'/runs.jsonl','utf8').trim().split('\n').map(JSON.parse)
  for(const row of lines){
    row.streamIds??=row.output
    const trace=readFileSync(d+'/'+row.engine+'.trace')
    row.traceHash=createHash('sha256').update(trace).digest('hex')
    row.set=set
    if(d===dev&&row.engine==='blazer')row.engine='pilot'
    rows.push(row)
  }
}
for(const set of ['development','holdout']){
  const batch=rows.filter(x=>x.set===set)
  assert.equal(new Set(batch.map(x=>x.traceHash)).size,1)
  const arms=batch.some(x=>x.engine==='pilot')?4:3
  assert.equal(batch.length,arms*5)
  for(const name of new Set(batch.map(x=>x.label))){
    const group=batch.filter(x=>x.label===name)
    assert.equal(new Set(group.map(x=>x.engine)).size,arms)
    assert.equal(new Set(group.map(x=>x.inputHash)).size,1)
    assert.equal(new Set(group.map(x=>x.outputHash)).size,1)
    assert.equal(new Set(group.map(x=>x.answer)).size,1)
    assert(group.every(x=>x.timings.cache_n===0&&x.output===(name==='Warmup'?4:24)))
  }
}
writeFileSync(root+'runs.jsonl',rows.map(x=>JSON.stringify(x)).join('\n')+'\n')
const cols='set engine label input output ttft tps ms peakRSS peakFoot diskBytes uploaded guessed_bytes used_bytes aligned_bytes pressure'.split(' ')
writeFileSync(root+'metrics.csv',[cols.join(','),...rows.map(row=>cols.map(key=>row[key]??row.stats[key]??row.pred[key]??'').join(','))].join('\n')+'\n')
writeFileSync(root+'screen.txt',execFileSync('python3',[root+'replay.py',dev+'/previous.trace']))
