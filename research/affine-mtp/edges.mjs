import {spawnSync} from 'node:child_process'
import assert from 'node:assert/strict'
const cases=[[1,1],[18,2],[63,3],[64,5],[65,10],[129,7],[1021,3],[1022,3],[0,1],[1,0]]
const input=cases.map(([n,limit])=>JSON.stringify({prompt:' a'.repeat(n),limit})).join('\n')+'\n'
function run(name){
  const r=spawnSync('.cache/'+name+'/worker',{env:{...process.env,LAB_MLX:'.cache/bench001/mlx4'},encoding:'utf8',input})
  assert.equal(r.status,0,r.stderr)
  const rows=r.stdout.trim().split('\n').map(JSON.parse)
  assert.equal(rows.length,cases.length)
  return rows
}
const base=run('affine-tile'),mtp=run('affine-mtp')
for(const [i,[n,limit]] of cases.entries()){
  const x=base[i],y=mtp[i]
  if(!limit||!n||n+limit>1024){
    assert(x.error&&x.error===y.error)
  }else{
    assert.equal(y.prompt_tokens,n)
    assert.deepEqual(y.tokens,x.tokens)
    assert.equal(y.text,x.text)
    assert(y.tokens.length<=limit)
    if(limit<3)assert.equal(y.mtp.attempts,0)
  }
  console.log(JSON.stringify({n,limit,matched:true,output:y.tokens?.length,attempts:y.mtp?.attempts,error:y.error}))
}
