// Compare files within each model, with both orders on the same Blazer binary.
import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'

const local = name=>new URL(name,import.meta.url)
const median=xs=>{const s=[...xs].sort((a,b)=>a-b), i=s.length/2;return (s[i-1]+s[i])/2}
const pair = (key,labels)=>{
  const runs=[0,1,2,3].map(i=>JSON.parse(readFileSync(local(key+'/chats/'+i+'.json'))))
  assert(runs[0].model===runs[3].model && runs[1].model===runs[2].model && runs[0].model!==runs[1].model)
  const cases=runs[0].rows.slice(2).map(r=>[r.name,r.prompt,64])
  assert.equal(cases.length,3)
  for (const r of runs) {
    assert.equal(r.fit,runs[0].fit)
    assert.deepEqual(r.settings,runs[0].settings)
    assert.equal(r.rows[1].answer,'B-904')
    assert(r.rows.slice(2).every(x=>x.seconds>x.first_s && x.first_s>0 && x.tps>0))
    assert.deepEqual(r.rows.slice(2).map(x=>[x.name,x.prompt,x.generated]),cases)
  }
  const groups=[[0,3],[1,2]].map((idx,j)=>{
    const rows=idx.flatMap(i=>runs[i].rows.slice(2))
    const stats=k=>median(rows.map(x=>x[k]))
    const peak=Math.max(...idx.map(i=>runs[i].peak_mib))
    const m={name:labels[j],ttft:stats('first_s'),tps:stats('tps'),total:stats('seconds'),peak:peak/1024}
    console.log(m.name, m.ttft.toFixed(3),m.tps.toFixed(2),m.total.toFixed(3),peak,idx.map(i=>runs[i].rows[1].answer))
    return {...m,rows}
  })
  const ratios=groups[0].rows.map((r,i)=>groups[1].rows[i].seconds/r.seconds)
  const speed=Math.exp(ratios.reduce((t,x)=>t+Math.log(x),0)/ratios.length)
  console.log(key,'second/first time ratio',speed,'wins',ratios.filter(x=>x<1).length)
  return groups
}
const canvas='<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="702" viewBox="0 0 1160 702"><rect width="1160" height="702" rx="16" fill="#101419"/><g font-family="Helvetica, Arial, sans-serif">'
let svg=canvas
const text=(x,y,s,n=19,c='#bdc9d8',w=400)=>svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+c+'" font-weight="'+w+'">'+s+'</text>'
text(47,61,'How long did a 64-token reply take?',39,'#f8fafc',700)
text(47,101,'Blazer  ·  Apple M4, 32 GiB  ·  Three prompts per model, two runs per prompt, reversed load order',21)
function section(y,title,rows) {
  text(48,y,title,24,'#fafbff',700)
  const l=y+42
  for(const [x,h] of [[48,'GGUF'],[323,'Request · 0 to 10 seconds'],[745,'First text'],[879,'Decode'],[1014,'Peak*']])text(x,l,h,18)
  rows.forEach(({name,ttft,tps,total,peak,rows},i)=>{
    const h=l+52+i*61, c=i?'#6edccd':'#ffac70'
    text(48,h,name,21,'#fafbff',600)
    for(const s of [0,5,10])svg+='<path d="M'+(326+31*s)+' '+(h-31)+'v49" stroke="#3d4857"/>'
    svg+='<rect x="326" y="'+(h-18)+'" width="'+(31*total)+'" height="19" rx="3" fill="'+c+'"/>'
    for(const r of rows)svg+='<circle cx="'+(326+31*r.seconds)+'" cy="'+(h+11)+'" r="3.4" fill="'+c+'" stroke="#101419"/>'
    text(649,h,total.toFixed(2),22,c,700)
    text(745,h,ttft.toFixed(2)+' s',21)
    text(879,h,tps.toFixed(2)+' t/s',21)
    text(1014,h,peak.toFixed(2)+' GiB',21)
  })
}
section(165,'Qwen3.5 4B   /   same BF16 source and calibration',pair('4b',['Local Q4_K_M','Blazer Quant']))
section(394,'Qwen4 35B A3B   /   6 GiB expert cache',pair('qwen4',['Ora 2.6 bpw','Unsloth UD-IQ2_XXS']))
text(47,617,'Bars show median request time. Each dot is one HTTP request. First text and decode are medians.',19)
text(47,651,'* Maximum process footprint across two launches. Small diagnostic sample with an embedding service open.',19)
writeFileSync(local('m4.svg'),svg+'</g></svg>\n')

// llama-perplexity prints cumulative means to five decimals over equal-size windows.
function windows(name) {
  let previous = 0
  const lines = readFileSync(local('4b/'+name+'.gguf.kl.chunks'),'utf8').trim().split('\n')
  assert.equal(lines.length,16)
  return lines.map((line,i)=>{
    const [n,mean]=line.split(' ').map(Number)
    assert.equal(n,i+1)
    const kl=n*mean-previous
    previous=n*mean
    return kl
  })
}
const a=windows('fixed'), b=windows('blazer')
// Each difference includes four rounded terms, bounded by (4n-2) * 0.000005.
const wins=a.filter((v,i)=>v-b[i]>(4*i+2)*0.000005).length
const fixed='#ffac70', blazer='#6edccd'
svg=canvas
text(47,60,'How closely did the 4B quants follow BF16?',38,'#fafbff',700)
text(47,102,'Mean KL divergence per section of a technical document. Lower is closer to the original model.',21)
text(47,161,'Local Q4_K_M',22,fixed,700)
text(258,161,'Blazer Quant',22,blazer,700)
text(565,161,'Blazer had lower divergence on '+wins+' of 16 sections.',21,'#fafbff')
for(let i=0;i<=4;i++){
  const y=540-83*i
  text(47,y+5,(i/100).toFixed(2),17)
  svg+='<path d="M110 '+y+'h995" stroke="#3d4857"/>'
}
for(let i=0;i<16;i++){
  const x=121+62*i
  for (const [dx,value,c] of [[0,a[i],fixed],[22,b[i],blazer]]) {
    assert(value>0 && value<=0.04)
    svg+='<rect x="'+(x+dx)+'" y="'+(540-8300*value)+'" width="19" height="'+(8300*value)+'" rx="2" fill="'+c+'"/>'
  }
  text(x+10,569,String(i+1).padStart(2,'0'),17)
}
text(47,623,'Each section contains 256 tokens. Both files used the same weights, calibration text and size budget.',19)
text(47,657,'Approximate section means from 2,032 next-token predictions on Apple M4. This measures fidelity only.',19)
writeFileSync(local('4b/fidelity.svg'),svg+'</g></svg>\n')
