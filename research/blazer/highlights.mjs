// Recompute the README comparisons from the archived measurements. No model downloads.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {fileURLToPath} from 'node:url'
process.chdir(fileURLToPath(new URL('..',import.meta.url)))
const json = path => JSON.parse(readFileSync(path,'utf8'))
const lines = path => readFileSync(path,'utf8').trim().split('\n').map(JSON.parse)
const median = values => {
  const v = values.toSorted((a,b)=>a-b)
  return (v[(v.length-1)>>1] + v[v.length>>1])/2
}
function pairs(data, key, ours, other, count) {
  const arm = name => new Map(data.filter(x=>x.arm===name).map(x=>[key(x),x]))
  const a=arm(ours), b=arm(other)
  assert.equal(a.size,count)
  assert.equal(b.size,count)
  return [...a].map(([k,x])=>[x,b.get(k)])
}
function summary(name,changes) {
  const wins=changes.filter(x=>x>0).length
  console.log(name, wins+'/'+changes.length, median(changes).toFixed(2)+'%')
}
const chats=lines('v0.01/measure.jsonl').filter(r=>r.kind==='full')
const saved=name=>pairs(chats,r=>r.index,'ours',name,30).map(([x,y])=>{
  assert.equal(x.n,128)
  assert.equal(y.n,128)
  if(name==='uzu')assert.equal(x.trim,y.trim)
  return 100*(1-x.ms/y.ms)
})
const vsUzu=saved('uzu').sort((a,b)=>a-b)
summary('Mirai vs Uzu, time saved',vsUzu)
for(const arm of ['mlx4','q4','mlx2'])summary('Different quant vs '+arm+', time saved',saved(arm))
const edits=pairs(lines('4b-followup/draft/requests.jsonl'),r=>r.task+r.round,'bounded','matched',24)
summary('Editing vs built-in lookup, time saved',edits.map(([x,y])=>{
  assert.deepEqual(x.tokens,y.tokens)
  return 100*(1-x.seconds/y.seconds)
}))
const mtp=pairs(lines('affine-smart/late/chats.jsonl'),r=>r.index,'adaptive','mlx',30)
const rate=r=>(r.tokens.length-1)*1000/(r.ms-r.first)
summary('4-bit vs MLX, decode gain',mtp.map(([x,y])=>{
  assert.equal(x.ids,y.ids)
  return 100*(rate(x)/rate(y)-1)
}))
const bf=pairs(json('long50/bf16.json').rows,r=>r.task,'mtp3-spread-bf16','max-bf16',10)
summary('BF16 with MTP vs MAX, time saved',bf.map(([x,y])=>{
  assert.equal(x.output_tokens,128)
  assert.equal(y.output_tokens,128)
  return 100*(1-x.ms/y.ms)
}))
const [flash]=lines('affine-flash/combined.jsonl')
const mlx=lines('affine-flash/controls.jsonl').find(r=>r.arm==='mlx')
assert.equal(flash.ids,mlx.ids)
assert.deepEqual(flash.tokens,mlx.tokens)
summary('64K vs MLX, peak footprint saved',[100*(1-flash.peak/mlx.peak)])

// Each bar is one matched HTTP request. Keep negative outcomes visible.
const wins=vsUzu.filter(x=>x>0).length
const axis=315, scale=6, orange='#ff844a',blue='#78c5ed'
const svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 460" width="1200" height="460" font-family="Helvetica Neue,Arial,sans-serif">',
  '<title>Blazer and Uzu on the same 30 chats</title>',
  '<rect width="1200" height="460" rx="20" fill="#121924"/>']
function label(x,y,text,size=20,color='#c4d0de',bold=400) {
  svg.push('<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+bold+'">'+text+'</text>')
}
label(46,48,'BLAZER    /    APPLE M4     +     32 GB    /    LOW POWER MODE',18,orange,700)
label(46,107,'Blazer finished first on '+wins+' of '+vsUzu.length+' chats',44,'#ffffff',700)
label(46,146,'Same Mirai 4B-S weights as Uzu 0.7.5   ·   128 tokens per reply   ·   Median time saved '+median(vsUzu).toFixed(2)+'%',23)
for(const pct of [20,10,0,-10]){
  const y=axis-scale*pct
  label(46,y+6,(pct>0?'+':'')+pct+'%',17)
  svg.push('<path d="M 115 '+y+' H 1158" stroke="'+(pct?'#2b384b':'#a2afc0')+'"/>')
}
for(const [i,v] of vsUzu.entries()){
  svg.push('<rect x="'+(116+i*35)+'" y="'+(axis-Math.max(0,v*scale)).toFixed(2)+'" width="27" height="'+Math.abs(v*scale).toFixed(2)+'" rx="2" fill="'+(v>0?orange:blue)+'"/>')
}
label(46,429,'Uzu faster',19,blue,700)
label(183,429,'Blazer faster',19,orange,700)
label(467,429,'Each bar shows time saved on one full request, sorted by result.',20)
writeFileSync('blazer/uzu.svg',svg.join('\n')+'\n</svg>\n')
