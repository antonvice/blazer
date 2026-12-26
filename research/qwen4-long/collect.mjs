// Supply completed server directories in execution order. Allow a split first block.
import assert from 'node:assert/strict'
import {createHash} from 'node:crypto'
import {readFileSync,writeFileSync} from 'node:fs'
const out='research/qwen4-long/'
const chats=JSON.parse(readFileSync(out+'chats.json'))
const rows=[],arms=[]
let options
for(const dir of process.argv.slice(2)){
  const runs=readFileSync(dir+'/runs.jsonl','utf8').trim().split('\n').map(JSON.parse)
  for(const engine of new Set(runs.map(r=>r.engine))){
    const block=Math.floor(arms.length/2)
    const side=arms.length%2
    const slice=chats.slice(5*block,5*block+5)
    const args=JSON.parse(readFileSync(dir+'/'+engine+'.args.json')).args
    args[args.indexOf('--port')+1]='PORT'
    options??=args
    assert.deepEqual(args,options)
    assert.equal(engine,(block+side)%2?'blazer':'stock')
    const trace=readFileSync(dir+'/'+engine+'.trace')
    assert(trace.length>1000 && ['MCT1','MCT2'].includes(trace.toString('ascii',0,4)))
    const traceHash=createHash('sha256').update(trace).digest('hex')
    const arm=runs.filter(r=>r.engine===engine)
    assert.deepEqual(arm.map(r=>[r.label,r.cap]),[['Warmup',4],...slice.map(([s,n])=>[s,n])])
    for(const r of arm){
      assert.equal(r.context,1024)
      assert.equal(r.cacheMiB,8192)
      assert.equal(r.ubatch,32)
      assert.equal(r.timings.cache_n,0)
      assert(r.output<=r.cap && r.output>=2 && r.input+r.cap<r.context)
      assert(r.ttft>0 && r.tps>0 && r.ms>r.ttft && r.peakRSS>0 && r.peakFoot>0 && r.pressure<4)
      if(engine==='blazer'){
        const p=r.pred,s=r.stats
        assert(p.shared_bytes>0 && s.batch_us>0 && s.batch_us<s.upload_us)
        assert.equal(p.shared_bytes+p.used_bytes,s.uploaded)
        assert(p.guessed_bytes>=p.used_bytes && p.aligned_bytes>=s.uploaded)
      }
      rows.push({...r,block,side,traceHash})
    }
    arms.push(engine)
  }
}
assert.equal(arms.length,12)
for(let i=0;i<rows.length;i+=12){
  for(let j=i;j<i+6;j++){
    const a=rows[j],b=rows[j+6]
    for(const k of ['label','inputHash','input','cap','traceHash','outputHash','output','answer'])
      assert.equal(a[k],b[k],a.label+' differs on '+k)
    assert.equal(a.output,a.cap)
  }
}
writeFileSync(out+'runs.jsonl',rows.map(r=>JSON.stringify(r)).join('\n')+'\n')
const cols='block side engine label input cap output ttft tps ms peakRSS peakFoot promptIO diskBytes hits misses uploaded batch_bytes batch_hits batch_misses upload_us batch_us shared_bytes guessed_bytes used_bytes aligned_bytes pressure'.split(' ')
writeFileSync(out+'metrics.csv',[cols.join(','),...rows.map(r=>cols.map(k=>r[k]??r.stats[k]??r.pred[k]??'').join(','))].join('\n')+'\n')
console.log('Collected',rows.length,'requests including warm-ups')
