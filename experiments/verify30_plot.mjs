// Plots are regenerated only from validated, matched requests and operator runs.
import fs from 'node:fs'
const root=process.argv[2]
const read=f=>JSON.parse(fs.readFileSync(root+'/'+f+'.json'))
const {q4,bf}=read('summary')
const op=read('operators')
const ink='#152c42',slate='#546c80',blue='#4063a5',green='#007763',rust='#ae4720',line='#dbe5ed'
const pct=x=>(x>0?'+':'')+x.toFixed(Math.abs(x)<0.05?2:1)+'%'
let svg
function label(x,y,s,size=16,c=ink,bold=false,align='start'){
  svg+='<text x="'+x+'" y="'+y+'" text-anchor="'+align+'" font-size="'+size+'" font-weight="'+(bold?700:400)+'" fill="'+c+'">'+s+'</text>\n'
}
function rect(x,y,w,h,c){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+c+'"/>\n'
}
const rule=y=>rect(40,y,1120,1,line)
function start(h,title,detail){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  rect(0,0,1200,h,'white')
  label(40,39,'QWEN3.5-4B     /     APPLE M4     /     METAL',15,green,true)
  label(40,83,title,32,ink,true)
  label(40,116,detail,17,slate)
}
function save(name){
  if(/undefined|NaN|Infinity/.test(svg))throw Error('Invalid figure '+name)
  fs.writeFileSync(root+'/'+name+'.svg',svg+'</g></svg>\n')
}
function change(x,y,v){
  label(x,y,pct(v),18,v>=0?green:rust,true)
}
const stock='stock-fresh-q4',fixed='mtp3-kv-q4',candidate='mtp3-four-q4',max='max-bf16',native='mtp3-compact-bf16'
const entries=[
 [q4.data,[[stock,'Stock llama.cpp',slate],['mtp3-stock-q4','Stock + MTP','#88558b'],[fixed,'Existing MTP',blue],[candidate,'MTP + '+q4.choice,green]]],
 [bf.data,[[max,'Modular MAX',slate],[native,'Our BF16 + MTP',blue]]]
]
start(956,'How quickly did each engine answer?',
  '30 new document prompts, 128 tokens per reply. The two groups use different target precisions. Compare within each group.')
for(const [i,[name,field,units]] of [['First text ↓','ttft_ms','s'],['Pooled decode ↑','pooled','t/s'],['Full request ↓','ms','s']].entries()){
  const x=244+i*314
  label(x,164,name,18,ink,true)
  entries.forEach(([data,engines],j)=>{
    const peak=Math.max(...engines.map(([id])=>data[id][field]))
    engines.forEach(([id,arm,c],k)=>{
      const val=data[id][field], y=(j?478:236)+k*45
      if(!i)label(40,y,arm,17,c,true)
      rect(x,y-15,185*val/peak,17,c)
      label(x+280,y,(val/(units==='s'?1000:1)).toFixed(2)+' '+units,17,ink,false,'end')
    })
  })
}
label(40,199,'Q4_K_M   ·   GGUF',15,slate,true)
rule(403)
label(40,441,'BF16   ·   MAX safetensors and our GGUF conversion',15,slate,true)
rule(557)
label(40,599,'Paired changes',22,ink,true)
;['Decode gain','Time saved','Faster replies','Text matches'].forEach((t,i)=>label(438+186*i,641,t,16,slate,true))
;[['Existing MTP vs llama.cpp',q4.current],['Existing MTP vs stock + MTP',q4.existingMtp],
  ['MTP + '+q4.choice+' vs llama.cpp',q4.challenger],
  ['MTP + '+q4.choice+' vs stock + MTP',q4.sameDepth],
  ['MTP + '+q4.choice+' vs existing MTP',q4.kernel],['Our BF16 + MTP vs MAX',bf.matched]].forEach(([t,d],i)=>{
  const y=680+40*i
  label(40,y,t,17,ink,true)
  change(438,y,d.decode_tps.pct)
  change(624,y,-d.ms.pct)
  label(810,y,d.ms.wins+' / '+d.n,18,ink,true)
  label(996,y,d.matches+' / '+d.n,18,ink,true)
})
rule(904)
label(40,933,'Bars scale within each group. Times are medians. Pooled decode uses total decode seconds. Changes are medians of paired ratios.',15,slate)
save('engines')

start(1344,'Which individual requests finished sooner?',
  'Total time saved on each 128-token reply. Green means faster. Orange means slower. All columns use the same scale.')
const columns=[q4.current,q4.existingMtp,q4.kernel,bf.matched]
const scale=10*Math.ceil(Math.max(...columns.flatMap(d=>d.pairs.map(p=>Math.abs(p.ms))))/10)
const types=['advice','fiction','extract','analysis','code','chinese']
const sorted=types.flatMap(k=>columns[0].pairs.filter(p=>p.task.startsWith(k+'_')).map(p=>p.task))
;['Existing vs llama.cpp','Existing vs stock + MTP','New Q4 vs existing MTP','Our BF16 vs MAX'].forEach((s,i)=>{
  const x=360+i*222
  label(x,160,s,16,ink,true,'middle')
  rect(x,184,1,972,'#9cadaf')
  sorted.forEach((name,j)=>{
    const y=207+32*j
    if(!i){
      if(j%5===0)rule(y-22)
      label(40,y,name.replace('_',' / '),16,ink,true)
    }
    const v=-columns[i].pairs.find(p=>p.task===name).ms
    const w=67*v/scale,c=v>=0?green:rust
    rect(x+Math.min(0,w),y-12,Math.abs(w),14,c)
    label(x+w+Math.sign(v||1)*6,y,pct(v),15,c,true,v>=0?'start':'end')
  })
})
rule(1162)
label(40,1200,'Existing MTP vs ordinary llama.cpp by draft vocabulary',20,ink,true)
for(const [i,k] of ['compact','fallback'].entries()){
  const group=q4.byHead[k]
  if(group)label(40+545*i,1236,(i?'Switched to full vocabulary':'Stayed compact')+'     '+group.wins+' / '+group.n+' faster     '+pct(-group.delta_ms_pct)+' time saved',17,ink,true)
}
label(40,1266,'Group membership depends on generated text. The two groups contain different tasks.',16,slate)
label(40,1297,'New Q4 uses the '+q4.choice+' kernel. All Q4 MTP engines draft up to three tokens. The first column compares against ordinary decoding.',16,slate)
label(40,1325,'MAX runs the original BF16 checkpoint. Our BF16 target uses a separate quantized draft head. The Q4 kernel is inactive there.',16,slate)
save('pairs')

start(1004,'Four-position verification on the M4',
  'Time per synchronized graph on captured inputs. The bars show the initial screen. Each operator has its own scale.')
;['ffn','head'].forEach((k,i)=>{
  const x=40+577*i, {selected,screen,confirm,bytes}=op[k]
  const stats=screen.stats
  label(x,165,i?'Q6_K · vocabulary projection':'Q4_K · gate, up and SwiGLU',21,ink,true)
  label(x,196,(bytes/1e6).toFixed(2)+' MB of packed weights per call',16,slate)
  const max=Math.max(...Object.values(stats).map(s=>s.ms))
  Object.entries(stats).forEach(([key,v],j)=>{
    const y=243+38*j
    label(x,y,key,16,ink,key===selected)
    rect(x+100,y-14,309*v.ms/max,16,key==='stock'?slate:key===selected?green:'#b4c9d8')
    label(x+509,y,v.ms.toFixed(3)+' ms',16,ink,true,'end')
  })
  label(x,531,'Independent check · '+selected,19,ink,true)
  const control=confirm.stats.stock, test=confirm.stats[selected]
  label(x,563,control.ms.toFixed(3)+' → '+test.ms.toFixed(3)+' ms     ·     '+test.wins+' / 56 faster',17)
  label(x,595,control.logicalGBps.toFixed(1)+' → '+test.logicalGBps.toFixed(1)+' GB/s of logical weights',17)
})
rule(494)
rule(626)
label(40,666,'Selected server kernel · '+q4.choice+' vs existing MTP on the 30 new prompts',21,ink,true)
;[['Four-position time saved',-q4.kernel.four_ms.pct],['Decode gain',q4.kernel.decode_tps.pct],
  ['Full time saved',-q4.kernel.ms.pct]].forEach(([name,value],i)=>{
  const x=40+i*386
  label(x,705,name,17,slate)
  change(x,738,value)
})
rule(765)
const mma=read('mma').head, check=mma.confirm.stats
label(40,806,'Follow-up on older captures only · FP32 matrix instructions for the vocabulary projection',21,ink,true)
label(40,842,'Screen medians in ms     '+Object.entries(mma.screen.stats).map(([k,v])=>k+'   '+v.ms.toFixed(2)).join('     /     '),17,slate)
label(40,880,'Independent check · '+mma.selected+' vs stock',18,ink,true)
label(40,918,check.stock.ms.toFixed(3)+' → '+check[mma.selected].ms.toFixed(3)+' ms     ·     '+check[mma.selected].wins+' / 56 faster     ·     '+pct(check[mma.selected].change)+' paired time',18,rust,true)
rule(953)
label(40,983,'Logical GB/s divides packed bytes by measured time. It does not measure DRAM transactions. Green marks the selected variants.',15,slate)
save('verification')
