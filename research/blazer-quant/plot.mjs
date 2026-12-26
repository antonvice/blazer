import {readFileSync,writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'

const four = process.argv[2]==='4b'
const file = f=>new URL((four?'4b/':'first/')+f,import.meta.url)
const read = f=>readFileSync(file(f),'utf8').trim().split('\n')
const models=['fixed','blazer'].map(f=>new Map(read(f+'.txt').map(s=>s.split(' '))))
const chosen = new Set(read('scores.txt').slice(0,-1).map(s=>s.split(' ')[0]))
const changed=[...chosen].filter(k=>models[0].get(k)!==models[1].get(k))
assert.equal(chosen.size,four?200:150)
const layers = four?32:24, pitch = 864/layers, width = pitch-6
const ops = ['attn_qkv','attn_gate','ssm_out','attn_q','attn_k','attn_v','attn_output','ffn_gate','ffn_up','ffn_down']
if (four) ops.splice(0,2,'attn_qkv_gate','ssm_beta_alpha')
assert.equal([...chosen].filter(k=>ops.includes(k.split('.')[2])).length,chosen.size)
const colors={q3_K:'#7460b0',q4_K:'#364352',q5_K:'#55cebe',q6_K:'#ff9e57'}
let svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 820" width="1120" height="820"><rect width="1120" height="820" rx="20" fill="#101419"/><g font-family="Helvetica, Arial, sans-serif">'
const text=(x,y,s,n=19,c='#acbac9',w=400)=>svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+c+'" font-weight="'+w+'">'+s+'</text>'
const cell=(x,y,c)=>svg+='<rect x="'+x+'" y="'+y+'" width="'+width+'" height="22" rx="4" fill="'+c+'"/>'
text(40,52,'Where Blazer spent the bits',35,'#fafbff',700)
text(40,88,'Qwen3.5 '+(four?'4B':'0.8B')+'    /    '+changed.length+' of '+chosen.size+' calibrated matrices changed type. The other '+(models[0].size-chosen.size)+' tensors kept their types.',20)
for (const [idx,label] of ['Q4_K_M','Blazer Quant'].entries()) {
  let top=144+idx*323
  text(40,top,label,23,'#f1f3f6',700)
  for(let b=0;b<layers;b++) text(202+(width-18)/2+b*pitch,top,String(b).padStart(2,'0'),16)
  ops.forEach((op,i)=>{
    const y=top+14+i*27
    text(40,y+17,op,17)
    for(let b=0;b<layers;b++){
      const k='blk.'+b+'.'+op+'.weight'
      if(chosen.has(k))cell(202+b*pitch,y,colors[models[idx].get(k)])
    }
  })
}
Object.entries(colors).filter(([k])=>[...models[1].values()].includes(k)).forEach(([k,c],i)=>{cell(40+i*128,766,c);text(80+i*128,784,k.toUpperCase())})
text(484,784,'Columns are model blocks. Blank cells have no such projection.',18)
writeFileSync(file('allocation.svg'),svg+'</g></svg>\n')
