import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
const dirs=process.argv.slice(2)
assert.equal(dirs.length,4)
const arm=d=>readFileSync(d+'/runs.jsonl','utf8').trim().split('\n').map(JSON.parse)
const lines=['label,order,input,output,staged_ms,shared_ms,staged_ttft,shared_ttft,staged_batch_us,shared_batch_us,staged_upload_us,shared_upload_us,uploaded,shared_bytes,output_hash']
for(const [s,b] of [[0,1],[3,2]]){
  assert(readFileSync(dirs[s]+'/blazer.trace').equals(readFileSync(dirs[b]+'/blazer.trace')))
  const old=arm(dirs[s]),now=arm(dirs[b])
  assert.equal(old.length,3)
  assert.equal(now.length,3)
  for(const [i,r] of old.entries()){
    const v=now[i]
    assert.equal(r.pred.shared_bytes,0)
    assert(v.pred.shared_bytes>0)
    for(const k of ['label','inputHash','output','outputHash','answer'])assert.equal(r[k],v[k])
    for(const k of ['uploaded','misses','hits','batch_bytes'])assert.equal(r.stats[k],v.stats[k])
    if(i)lines.push([r.label,s===0?'staged first':'shared first',r.input,r.output,r.ms,v.ms,r.ttft,v.ttft,r.stats.batch_us,v.stats.batch_us,r.stats.upload_us,v.stats.upload_us,r.stats.uploaded,v.pred.shared_bytes,r.outputHash].join(','))
  }
}
writeFileSync('research/qwen4-long/upload.csv',lines.join('\n')+'\n')
