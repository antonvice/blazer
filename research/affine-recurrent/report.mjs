import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
import {execFileSync} from 'node:child_process'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const load=name=>readFileSync(name+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
const sum=a=>a.reduce((x,y)=>x+y,0)
const samples=load('stages')
// Positive counts are target forwards. Negative counts are auxiliary passes.
// First selection precedes the final draft prime.
const last=samples.findIndex(r=>r.ms.head!==undefined)
const prompt=samples.slice(0,last+1),ms={}
assert(last===30&&sum(prompt.map(r=>Math.max(r.count,0)))===2048)
for(const r of prompt)for(const [op,t] of Object.entries(r.ms))ms[op]=(ms[op]??0)+t
const total=sum(Object.values(ms))
const buckets=[
  ['FFN gate and up',['up']],['FFN down',['down']],
  ['Recurrent input',['rec_in']],['Recurrent output',['rec_out']],
  ['Attention projections',['attn_in','attn_out']],['Recurrent state scan',['scan']],
  ['Attention scores, softmax and values',['scores','causal','values']],
  ['Convolution, coefficients and gate',['conv','coefficients','recurrentGate']]]
const groups=buckets.map(([name,keys])=>[name,100*sum(keys.map(k=>ms[k]))/total])
groups.push(['Other stages',100-sum(groups.map(g=>g[1]))])
let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="706" font-family="Helvetica Neue,Arial,sans-serif"><rect width="100%" height="100%" fill="#f9fbfc"/>'
function text(x,y,label,size=20,fill='#122e40',weight=400){
  svg+='<text x="'+x+'" y="'+y+'" fill="'+fill+'" font-weight="'+weight+'" font-size="'+size+'">'+label+'</text>'
}
text(48,47,'QWEN3.5-4B    /    MLX 4-BIT    /    APPLE M4    /    2,048 INPUT TOKENS',16,'#586c7f',650)
text(48,99,'Where the GPU spends time before the first token',37,'#142b41',700)
text(48,142,'Feed-forward and recurrent projections account for '+sum(groups.slice(0,4).map(g=>g[1])).toFixed(1)+'% of measured stage time.',22)
for(const [i,[name,p]] of groups.entries()){
  const y=196+i*48,c=i<2?'#355ec4':i<4?'#007966':'#607589'
  text(48,y,name)
  svg+='<rect x="415" y="'+(y-19)+'" width="'+p*16+'" height="23" rx="3" fill="'+c+'"/>'
  text(425+p*16,y,p.toFixed(1)+'%',19,c,650)
}
text(48,645,'Metal timestamps from one diagnostic run. Each dispatch uses a separate encoder, which changes execution costs.',18,'#526e7d')
text(48,676,'Percentages exclude loading, CPU work, gaps between stages and generation after the first token.',18,'#526e7d')
writeFileSync('profile.svg',svg+'</svg>')
execFileSync('rsvg-convert',['profile.svg','-o','profile.png'])
console.log(groups)
if(process.argv.includes('--profile'))process.exit()
const pairs=load('pairs')
assert.equal(pairs.length,8)
const expected=load('../affine-flash/confirm').concat(load('../affine-flash/short')).filter(r=>r.arm==='mlx')
const diagnostic=JSON.parse(readFileSync('profile.json'))
const stock=expected.find(x=>x.n===2048)
assert.equal(createHash('sha256').update(JSON.stringify(diagnostic.ids)).digest('hex'),stock.ids)
assert.deepEqual(diagnostic.tokens,stock.tokens)
const checks=[]
for(const [i,r] of pairs.entries()){
  const match=expected.find(x=>x.n===r.n)
  assert.equal(r.ids,match.ids)
  assert.deepEqual(r.tokens,match.tokens)
  assert(r.first>0&&r.ms>r.first&&r.power===1&&(!i||r.begin>=pairs[i-1].end))
  if(i%2===0)continue
  const [b,t]=pairs.slice(i-1,i+1).sort((a,b)=>a.arm.localeCompare(b.arm))
  assert(b.arm==='base'&&t.arm==='tuned'&&b.n===t.n)
  checks.push({n:b.n,baseline_first_s:b.first/1000,tuned_first_s:t.first/1000,
    baseline_s:b.ms/1000,tuned_s:t.ms/1000,
    saved_first_pct:100*(1-t.first/b.first),saved_request_pct:100*(1-t.ms/b.ms)})
}
const monitor=readFileSync('pairs-load.log','utf8').trim().split('\n').map(s=>s.split(' ').map(Number))
const elevated=monitor.filter(a=>a[1]!==1).length
const swapouts=monitor.at(-1).at(-1)-monitor[0].at(-1)
const tiles=load('tiles')
assert.equal(tiles.length,10)
const medians=tiles.filter(r=>r.m===128).map(({n,k,ms})=>{
  assert.equal(Object.keys(ms).length,9)
  const t=Object.entries(ms).map(([name,x])=>{
    assert.equal(x.length,18)
    x.sort((a,b)=>a-b)
    return [name,(x[8]+x[9])/2]
  }).sort((a,b)=>a[1]-b[1])
  return {k,n,median:Object.fromEntries(t)}
})
const stats={groups,ms,total,checks,monitor:{samples:monitor.length,elevated,swapouts},medians}
console.log(checks)

const rows=load('positions')
assert.deepEqual(rows.map(r=>r.pos+r.count),[128,2048,16384,65536,65536,16384,2048])
const parts=[
  ['Feed-forward',['up','down'],'#355ec4'],
  ['Recurrent projections',['rec_in','rec_out'],'#007966'],
  ['Recurrent scan',['scan'],'#41a89c'],
  ['Attention over history',['scores','causal','values','nativeStrip','finish'],'#ba521a'],
  ['Other operations',[],'#718292']]
const positions=[2048,16384,65536].map(end=>{
  const shares=rows.filter(r=>r.pos+r.count===end).map(({ms})=>{
    const duration=sum(Object.values(ms))
    const a=parts.map(([,keys])=>100*sum(keys.map(k=>ms[k]??0))/duration)
    a[4]=100-sum(a)
    return a
  })
  return {end,shares,mean:shares[0].map((x,i)=>(x+shares[1][i])/2)}
})
svg='<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="615" font-family="Helvetica Neue,Arial,sans-serif"><rect width="100%" height="100%" fill="#f9fbfc"/>'
text(48,49,'QWEN3.5-4B    /    MLX 4-BIT    /    APPLE M4    /    SYNTHETIC HISTORY',16,'#586c7f',650)
text(48,104,'What changes as the prompt grows?',39,'#142b41',700)
text(48,146,'Share of measured GPU stage time in a 128-token block ending at each position',22)
for(const [j,{end,mean}] of positions.entries())text(515+220*j,212,end.toLocaleString('en-US'),24,'#13293b',650)
for(const [i,[name,,color]] of parts.entries()){
  const y=260+i*52
  text(48,y,name,22)
  for(const [j,{mean}] of positions.entries()){
    const x=450+220*j
    svg+='<rect x="'+x+'" y="'+(y-20)+'" width="'+(mean[i]*1.9)+'" height="22" rx="3" fill="'+color+'"/>'
    text(x+125,y,mean[i].toFixed(1)+'%',18,color,600)
  }
}
text(48,545,'Layers 0–3, two passes each. Real weights with synthetic inputs, fabricated KV and reset recurrent state.',18,'#526e7d')
text(48,577,'This isolates the target block. Full prompt latency, draft work, output selection and answer quality are excluded.',18,'#526e7d')
writeFileSync('positions.svg',svg+'</svg>')
execFileSync('rsvg-convert',['positions.svg','-o','positions.png'])
const ref=load('attention').filter(r=>r.relative_l2!==undefined)
assert.equal(ref.length,15)
const maxError=Math.max(...ref.map(r=>r.relative_l2))
assert(maxError<=.005)
Object.assign(stats,{maxError,positionLabels:parts.map(p=>p[0]),positions})
console.log(positions,stats.monitor,maxError)
writeFileSync('stats.json',JSON.stringify(stats,null,2)+'\n')
