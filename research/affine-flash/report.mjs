// Rebuild with node research/affine-flash/report.mjs. K = 1024, GB = 10^9.
import assert from 'node:assert/strict'
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
process.chdir(fileURLToPath(new URL('.',import.meta.url)))
const read=name=>readFileSync(name,'utf8').trim().split('\n')
const load=name=>read(name+'.jsonl').map(JSON.parse)
const median=a=>{const b=a.toSorted((x,y)=>x-y);return (b[b.length>>1]+b[(b.length-1)>>1])/2}
const green='#007763', blue='#3461be', gray='#53687e', ink='#132e42', red='#b54927', grid='#d9e1e8'
let svg=''
function label(x,y,text,size=19,color=ink,bold=400,align='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" fill="'+color+'" font-weight="'+bold+'" text-anchor="'+align+'">'+text+'</text>'
}
function box(x,y,w,h,color,r=0){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="'+r+'" fill="'+color+'"/>'
}
function header(title,sub){
  svg=''
  label(50,47,'QWEN3.5-4B    /    MLX 4-BIT    /    APPLE M4    /    32 GB',16,gray,700)
  label(50,100,title,38,ink,700)
  label(50,140,sub,21,gray)
}
function save(name,h){
  writeFileSync(name+'.svg','<svg xmlns="http://www.w3.org/2000/svg" width="1280" height="'+h+'" font-family="Helvetica Neue, Helvetica, sans-serif"><rect width="100%" height="100%" fill="#fbfcfe"/>'+svg+'</svg>')
  execFileSync('rsvg-convert',[name+'.svg','-o',name+'.png'])
}
const tests=['mixed-attn','cached'].map(load)
header('Fused attention pays off at longer histories','128 new queries per call   /   Time saved vs our separate kernels   /   Two runs on a shared Mac')
label(50,204,'History',18,gray,600)
label(400,204,'Slower',18,red,600)
label(660,204,'Faster',18,green,600)
label(933,204,'Before → fused',18,gray,600)
label(1220,204,'Saved',18,gray,600,'end')
box(594,221,2,406,grid)
const kernels=[]
for(const [i,k] of [2,8,32,64].entries()){
  label(50,282+104*i,k+'K',26,ink,700)
  for(const [j,rows] of tests.entries()){
    const {ms,relative_l2}=rows.find(r=>r.kv===1024*k&&r.q===128)
    assert(ms.old.length===8&&ms.n32.length===8&&relative_l2.n32<.005)
    const a=median(ms.old),b=median(ms.n32),delta=100*(1-b/a)
    const color=delta>0?green:red, y=254+i*104+36*j
    kernels.push({run:j+1,k,before_ms:a,fused_ms:b,saved_pct:delta,relative_l2:relative_l2.n32})
    label(150,y,j?'B':'A',17,gray,600)
    box(595+Math.min(0,delta)*6,y-17,Math.abs(delta)*6,20,color,3)
    label(933,y,a.toFixed(1)+' → '+b.toFixed(1)+' ms',19)
    label(1220,y,(delta>0?'+':'')+delta.toFixed(1)+'%',20,color,700,'end')
  }
  box(50,319+i*104,1180,1,grid)
}
label(50,675,'Each number is the median of eight GPU timings. The fused kernel uses 32 partitions with FP32 softmax sums.',18,gray)
label(50,705,'Synthetic nonzero inputs, including the output gate. These timings cover one attention call inside prompt processing.',18,gray)
save('attention',740)
if(process.argv.includes('--kernels'))process.exit()
const short=load('short'),[doc]=load('document'),confirm=load('confirm'),[both]=load('combined')
const manifest=JSON.parse(readFileSync('../affine-long/sources.json')).prompts
const prior=load('../affine-long/sweep').find(r=>r.arm==='mojo'&&r.n===65536)
const earlier=load('../affine-long/stock').find(r=>r.n===65536)
const [old,stock]=load('controls')
assert.deepEqual([doc.arm,old.arm,stock.arm,both.arm],['strip','mojo','mlx','flash'])
const runs=[prior,earlier,...short,doc,old,stock,...confirm,both]
const replies=new Map(runs.filter(r=>r.arm==='mlx').map(r=>[r.n,r.tokens]))
for(const [i,r] of runs.entries()){
  assert(!i||runs[i-1].end<=r.begin,'overlapping processes')
  assert(r.first>0&&r.ms>r.first&&r.peak>0&&r.end>r.begin&&r.power===1)
  assert.equal(r.ids,manifest[r.n].ids)
  assert.equal(r.limit,32)
  assert.equal(r.tokens.length,32)
  assert.deepEqual(r.tokens,replies.get(r.n))
}
const summary=r=>({arm:r.arm,n:r.n,first_s:r.first/1000,total_s:r.ms/1000,peak_GB:r.peak/1e9,
  input_tps:1000*r.n/r.first,decode_tps:1000*(r.tokens.length-1)/(r.ms-r.first),out:r.tokens.length,
  reply_match:JSON.stringify(r.tokens)===JSON.stringify(replies.get(r.n))})
const pressure=name=>read(name+'-load.log').reduce((acc,s)=>{const key=s.split(' ')[1];acc[key]=(acc[key]??0)+1;return acc},{})
const rows=[old,doc,both,stock].map(summary)
const checks=load('check').filter(x=>x.relative_l2!==undefined)
assert(checks.length===20&&checks.every(x=>x.relative_l2<=.005))
assert.deepEqual(load('reference').filter(x=>x.relative_l2!==undefined),checks.slice(0,15))
const data={kernels,short:short.map(summary),docs:rows,max_error:Math.max(...checks.map(x=>x.relative_l2)),
  historical:[prior,earlier].map(summary),confirm:confirm.map(summary),
  pressure:Object.fromEntries(['short','document','controls','confirm','combined'].map(name=>[name,pressure(name)])),
  fused_saved:1-doc.first/old.first,combined_saved:1-both.first/old.first,peak_saved:1-both.peak/old.peak}
header('How long did the 64K document take?','65,536 input tokens   /   32-token reply cap   /   Same weights and input IDs   /   Lower is better')
label(310,213,'First token, seconds',21,gray,700)
label(864,213,'Peak process memory, GB',21,gray,700)
const firstScale=400/Math.max(...rows.map(r=>r.first_s))
for(const [i,row] of rows.entries()){
  const y=260+i*88, c=[gray,'#247e99',green,blue][i]
  label(50,y+14,['Previous Mojo','Fused attention','Fused + shared Q4','Stock MLX-LM'][i],24,c,700)
  label(50,y+40,['Second run','First run','Fourth run','Third run'][i],17,gray)
  const w=row.first_s*firstScale, m=row.peak_GB*20
  box(310,y-6,w,36,c,5);label(324+w,y+20,row.first_s.toFixed(1),21,c,700)
  box(864,y-6,m,36,c,5);label(878+m,y+20,row.peak_GB.toFixed(2),21,c,700)
}
box(50,605,1180,1,grid)
label(50,650,'One run per configuration. All four generated the same 32 tokens. The reply cap cut off the second part of the answer.',19,gray)
label(50,683,'One benchmark worker at a time, fresh prompt cache and Low Power Mode. First-token time excludes loading the model.',18,gray)
save('document',723)

function quarters(r){
  assert.equal(r.progress.length,32)
  return [7,15,23,31].map(i=>{
    assert.equal(r.progress[i][0],(i+1)*2048)
    return r.progress[i][1]-(i<8?0:r.progress[i-8][1])
  })
}
const q=[quarters(old),quarters(doc)]
data.quarters=[...q,quarters(both)]
header('Where the wait changed','Seconds per 16K input tokens in the same document   /   Each pair compares two separate runs')
const scale=670/Math.max(...q.flat())
for(let i=0;i<4;i++){
  const y=203+i*102
  label(50,y+36,i*16+'–'+(i+1)*16+'K',22,ink,700)
  for(let j=0;j<2;j++){
    const c=j?green:gray,sec=q[j][i],dy=y+j*33
    label(195,dy+14,j?'Fused':'Previous',17,c,600)
    box(300,dy-6,sec*scale,24,c,3)
    label(314+sec*scale,dy+14,sec.toFixed(1)+' s',17,c,600)
  }
  const dt=q[1][i]-q[0][i]
  label(1220,y+34,(dt>0?'+':'')+dt.toFixed(1)+' s',22,dt>0?red:green,700,'end')
  box(50,y+73,1180,1,grid)
}
label(50,630,'Both runs use the same attention path for the first 16K. The fused path begins with the next 128-token block.',19,gray)
label(50,662,'Negative differences mean less waiting. The measurements can include variation in background activity and temperature.',18,gray)
save('quarters',700)
console.log('16K intervals',q)
const chunks=load('chunks')
assert.equal(chunks.length,12)
for(const [i,r] of chunks.entries()){
  assert.equal(r.ids,manifest[2048].ids)
  assert.deepEqual(r.tokens,short[0].tokens)
  assert(r.begin>=(i?chunks[i-1].end:doc.end))
  assert(r.end<=old.begin)
}
const mean=(rs,f)=>rs.reduce((s,r)=>s+r[f],0)/rs.length/1000
header('What makes 2K prompt processing faster?','Seconds per request   /   Two passes in reverse order   /   All 12 replies matched across both engines')
label(50,195,'Engine',18,gray,600)
label(274,195,'Chunk',18,gray,600)
label(425,195,'Time to first token',18,gray,600)
label(955,195,'First token',18,gray,600)
label(1220,195,'Full request',18,gray,600,'end')
const settings=[['mlx',128],['mlx',512],['mlx',2048],['mojo',128],['mojo',512],['mojo',128,true]]
data.chunks=settings.map(([arm,chunk,panel=false],i)=>{
  const g=chunks.filter(r=>r.arm===arm&&r.chunk===chunk&&r.panel===panel)
  assert.equal(g.length,2)
  const first=mean(g,'first'),total=mean(g,'ms'),color=panel?green:arm==='mlx'?blue:gray
  const y=248+i*59
  label(50,y,arm==='mlx'?'MLX-LM':panel?'Mojo shared Q4':'Mojo previous',21,color,650)
  label(274,y,chunk,20)
  box(425,y-20,first*33,23,color,4)
  label(955,y,first.toFixed(2)+' s',20,color,700)
  label(1220,y,total.toFixed(2)+' s',20,color,700,'end')
  return {arm,chunk,panel,first,total}
})
box(50,421-29,1180,1,grid)
label(50,612,'Chunk size is the maximum number of input tokens processed together. MLX-LM reserves the last token for generation.',18,gray)
label(50,647,'Each bar shows the mean of two requests. Mojo shared Q4 stages both activations and unpacked weights on the GPU.',18,gray)
save('chunks',680)
data.confirmMeans=[1024,4096].map(n=>{
  const group=arm=>confirm.filter(r=>r.arm===arm&&r.n===n)
  const avg=arm=>[mean(group(arm),'first'),mean(group(arm),'ms')]
  const arms=['mojo','panel','mlx']
  assert.deepEqual(arms.map(a=>group(a).length),[2,2,1])
  return {n,...Object.fromEntries(arms.map(a=>[a,avg(a)]))}
})
console.log(data.docs,data.pressure,data.confirmMeans)
writeFileSync('stats.json',JSON.stringify(data,null,2)+'\n')
