import {existsSync,readFileSync,writeFileSync} from 'node:fs'
import {median,interval} from './step_stats.mjs'
import assert from 'node:assert/strict'
const path=(process.argv[2]||'research/uzu-next')+'/'
const read=name=>readFileSync(path+name,'utf8')
const rows=name=>read(name+'.jsonl').trim().split('\n').map(JSON.parse)
const med=(a,key)=>median(a.map(r=>r[key]))
const chosen=JSON.parse(read('choice.json'))
const report={chosen},sme=rows('sme')
assert.equal(sme.length,30)
report.sme=['in','up','down'].map(op=>{
  const a=sme.filter(r=>r.op===op)
  assert.equal(a.length,10)
  assert(a.every(r=>r.equal===r.n*16&&r.weight_pack_ms>0))
  return {op,sdot:med(a,'sdot_ms'),sme:med(a,'sme_ms'),prep:med(a,'weight_pack_ms'),
    wins:a.filter(r=>r.sme_ms<r.sdot_ms).length,ratio:med(a,'sdot_ms')/med(a,'sme_ms')}
})
const arms=['uzu','prior','tuned']
const all=rows('chats'),tasks=[...new Set(all.map(r=>r.task))]
const get=(task,arm)=>all.filter(r=>r.task===task&&r.arm===arm)
function score(all){
  const report={}
  assert.equal(all.length,36)
  assert.equal(tasks.length,6)
  const get=(task,arm)=>all.filter(r=>r.task===task&&r.arm===arm)
  for(const task of tasks){
    const a=all.filter(r=>r.task===task)
    assert.equal(new Set(a.map(r=>r.input)).size,1)
    assert.equal(new Set(a.filter(r=>r.ids).map(r=>r.ids)).size,1)
    assert(a.every(r=>r.n===16&&r.ttft>0&&r.ttft<r.ms))
    for(const arm of arms)assert.deepEqual(get(task,arm).map(r=>r.round),[1,2])
    assert.deepEqual(a.slice(0,3).map(r=>r.arm),a.slice(3).reverse().map(r=>r.arm))
  }
  report.chat=Object.fromEntries(arms.map(arm=>{
    const a=all.filter(r=>r.arm===arm)
    return [arm,{ms:med(a,'ms'),ttft:med(a,'ttft'),load:med(a,'load')}]
  }))
  function compare(arm,other,key){
    let wins=0,both=0,same=0,matchedWins=0
    const pair=tasks.map(task=>{
      const a=get(task,arm),b=get(task,other)
      const w=a.filter((r,i)=>r[key]<b[i][key]).length
      wins+=w;both+=Number(w===2)
      for(let i=0;i<2;i++)if(a[i].sha===b[i].sha){
        same++
        if(a[i][key]<b[i][key])matchedWins++
      }
      return {task,saved:100*(1-med(a,key)/med(b,key))}
    })
    return {arm,other,key,wins,both,same,matchedWins,saved:med(pair,'saved'),interval:interval(pair),pair}
  }
  report.comparisons=['ms','ttft'].flatMap(key=>[compare('tuned','prior',key),compare('tuned','uzu',key),compare('prior','uzu',key)])
  return report
}
Object.assign(report,score(all))
const corrected=existsSync(path+'corrected/chats.jsonl')?rows('corrected/chats'):[]
if(corrected.length)report.corrected=score(corrected)
const amc=rows('bandwidth')
report.amc=['idle','prior','tuned','decode','hash4'].map(name=>{
  const a=amc.filter(r=>r.name===name)
  assert.equal(a.length,3)
  return {name,read:med(a,'read'),write:med(a,'write'),total:median(a.map(r=>r.read+r.write))}
})
if(existsSync(path+'prefill.jsonl')){
  const a=rows('prefill')
  assert.equal(a.length,24)
  const wide=a.filter(r=>r.batch===32),base=a.filter(r=>r.batch===16)
  assert.deepEqual(wide.map(r=>[r.round,r.task,r.n]),base.map(r=>[r.round,r.task,r.n]))
  const wins=wide.filter((r,i)=>r.ms<base[i].ms)
  const pair=tasks.map(task=>{
    const time=b=>med(b.filter(r=>r.task===task),'ms')
    return {task,saved:100*(1-time(wide)/time(base))}
  })
  report.prefill={base:med(base,'ms'),wide:med(wide,'ms'),wins:wins.length,
    both:tasks.filter(t=>wins.filter(r=>r.task===t).length===2).length,
    same:wide.filter((r,i)=>r.token===base[i].token).length,saved:med(pair,'saved'),interval:interval(pair),pair}
}
if(existsSync(path+'steps.jsonl')){
  const a=rows('steps'),v=rows('validated')
  assert.deepEqual(v.map(r=>r.task),tasks)
  const dec=a.filter(r=>r.tokens===1)
  const gap=a.flatMap((r,i)=>r.position?[1000*(r.gpu_start-a[i-1].gpu_end)]:[])
  assert.equal(a.length-gap.length,tasks.length)
  assert.equal(a.reduce((s,r)=>s+r.tokens,0),tasks.reduce((s,t)=>s+get(t,'uzu')[0].input+15,0))
  assert(a.every(r=>r.gpu_end>r.gpu_start&&r.wait_ms>0))
  const matches=key=>v.filter(r=>r[key].every(Boolean)).length
  report.validation={reference:matches('reference'),prior:matches('prior'),commands:a.length,
    singleTokenCommands:dec.length,waitMs:med(dec,'wait_ms'),gpuMs:median(dec.map(r=>1000*(r.gpu_end-r.gpu_start))),
    medianGapMs:median(gap),maxGapMs:Math.max(...gap),gapFraction:gap.reduce((s,g)=>s+g,0)/v.reduce((s,r)=>s+r.ms,0)}
}
if(existsSync(path+'packed-worker.jsonl')){
  const matches=a=>a.filter(r=>r.reference.every(Boolean)).length
  const packed=rows('packed-worker')
  assert.deepEqual(packed.map(r=>r.tokens),rows('packed').map(r=>r.tokens))
  report.attention={matchingReplies:matches(packed),traces:[]}
  for(const name of ['deep','sphere']){
    for(const layer of [0,1,2]){
      const r=JSON.parse(read(name+'-'+layer+'.json'))
      assert(r.traceReplyMatchesRelease&&r.state.n===0&&r.trace.every(t=>t.count===0))
      assert(r.matchedScales===r.ids.length&&r.matchedSums===4*r.ids.length)
    }
    const v=JSON.parse(read('verify-'+name+'.json'))
    assert(v.labReplyMatchesRelease&&v.query.badScales===0&&v.query.badCodes===0)
    const attention=f=>JSON.parse(read(f+'.json')).trace.find(t=>t.name==='attention').count
    assert.equal(attention('packed-'+name),attention('verify-'+name))
    report.attention.traces.push({name,query:v.query,baseline:attention(name+'-3'),packed:attention('verify-'+name)})
  }
}
writeFileSync(path+'stats.json',JSON.stringify(report,null,2)+'\n')

// Same scale within each panel. Do not mix controller GB/s and replay GiB/s.
const colors=['#15549b','#97532f','#007c69']
let svg='<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="840" font-family="Helvetica, Arial, sans-serif">'
function rect(x,y,w,h,color){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" rx="3" fill="'+color+'"/>'
}
function label(x,y,s,size=16,weight=400,color='#172d47'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+weight+'" fill="'+color+'">'+s+'</text>'
}
function panel(x,y,title,labels,values,unit){
  label(x,y,title,21,600)
  const factor=250/Math.max(...values)
  values.forEach((v,i)=>{
    const top=y+22+i*31,c=colors[labels[i].startsWith('Uzu')?0:labels[i]==='Lab 16'||labels[i].includes('Prior')||labels[i].includes('SDOT')?1:2]
    label(x,top+14,labels[i],15)
    rect(x+118,top,v*factor,16,c)
    label(x+130+v*factor,top+14,v.toFixed(unit==='s'?3:2)+' '+unit,15,600,c)
  })
}
rect(0,0,1110,840,'#fafcff')
label(34,48,'Qwen3.5-4B-S   /   Apple M4',31,700)
label(34,79,'Six chats × two orders, 16 tokens per reply. First comparison before numerical corrections.',17)
const names=['Uzu','Prior','Split 32']
panel(36,134,'Time to first token',names,arms.map(a=>report.chat[a].ttft/1000),'s')
panel(570,134,'Complete HTTP request',names,arms.map(a=>report.chat[a].ms/1000),'s')
rect(34,273,1030,1,'#cbd8e6')
label(34,306,'Kernel experiments   /   separate from the HTTP comparison',19,600)
panel(36,350,'16-token CPU prompt tile',report.sme.flatMap(r=>[r.op+' SDOT',r.op+' SME']),report.sme.flatMap(r=>[r.sdot,r.sme]),'ms')
const decode=chosen.d.toSorted((a,b)=>a.rows-b.rows)
panel(570,350,'Mojo GPU decode per token',['Expanded','Packed ×1','Packed ×2','Packed ×4'],decode.map(r=>r.ms),'ms')
label(570,520,'Packed variants decode one to four rows per SIMD group.',15)
rect(34,565,1030,1,'#cbd8e6')
panel(36,607,'GPU memory traffic, system-wide',['Background','Prior prompt','Split prompt','Expanded chat','Packed ×4'],report.amc.map(a=>a.total),'GB/s')
const xp=JSON.parse(read('xcode.json'))
label(570,607,'Xcode replay   /   first FFN, 16 tokens',21,600)
label(570,656,xp.percent.kernelOccupancy+'% kernel occupancy',25,700,'#007c69')
label(570,698,xp.GiB_per_second.device.toFixed(2)+' GiB/s device bandwidth',25,700,'#007c69')
label(570,733,'Eight dispatches with fixed signed inputs and real weights.',15)
label(570,759,'The replay measures one kernel. Traffic at left includes',15)
label(570,780,'all graphics clients during model requests.',15)
label(34,820,'Medians across trials. CPU times include prompt packing and output transpose. Weight packing is paid separately.',15)
writeFileSync(path+'measures.svg',svg+'</svg>\n')
// Show both orders, including outliers hidden by the pooled medians.
svg='<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="605" font-family="Helvetica,Arial,sans-serif">'
rect(0,0,1000,605,'#fafcff')
label(27,42,'Time to first token varied across repeats',27,700)
label(27,72,'Seconds per request. Each line connects two runs of the same chat and configuration.',16)
names.forEach((n,j)=>label(27+150*j,108,n,17,600,colors[j]))
const max=Math.ceil(Math.max(...all.map(r=>r.ttft))/1000)
const x=t=>210+745*t/(max*1000)
for(let i=0;i<=max;i++){
  rect(x(i*1000),135,1,420,'#d7dfe7')
  label(x(i*1000)-4,580,i,14)
}
tasks.forEach((t,i)=>{
  const top=151+69*i
  label(27,top+21,t+'  ·  '+get(t,'uzu')[0].input+' tokens',16)
  arms.forEach((arm,j)=>{
    const [u,v]=get(t,arm).map(r=>x(r.ttft)),y=top+j*16,c=colors[j]
    rect(Math.min(u,v),y-1,Math.abs(v-u),2,c)
    for(const cx of [u,v])svg+='<circle cx="'+cx+'" cy="'+y+'" r="5" fill="'+c+'"/>'
  })
})
writeFileSync(path+'first.svg',svg+'</svg>\n')
if(corrected.length){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1110" height="435" font-family="Helvetica,Arial,sans-serif">'
  rect(0,0,1110,435,'#fafcff')
  label(35,49,'Qwen3.5-4B-S    /    Corrected prefill on Apple M4',30,700)
  label(35,82,'Six chats × two orders. Each response contains 16 tokens. Lower times are better.',17)
  const labels=['Uzu 0.7.5','Lab 16','Lab 32']
  const v=report.corrected.chat
  panel(35,135,'First token',labels,arms.map(a=>v[a].ttft/1000),'s')
  panel(570,135,'Complete request',labels,arms.map(a=>v[a].ms/1000),'s')
  rect(35,267,1030,1,'#c3d1de')
  label(35,304,'How often did the 32-token prompt tile beat Uzu?',20,600)
  const [c,d]=['ttft','ms'].map(key=>report.corrected.comparisons.find(r=>r.arm==='tuned'&&r.other==='uzu'&&r.key===key))
  label(35,341,c.wins+'/12 first tokens     ·     '+d.wins+'/12 full requests     ·     '+d.matchedWins+'/'+d.same+' full requests with identical replies',19,600,'#15549b')
  label(35,383,'Medians by engine. First token uses backend timers. Complete time includes local HTTP.',16)
  label(35,408,'The 16- and 32-token paths both use the revised arithmetic and the same expanded two-row Mojo decoder.',16)
  writeFileSync(path+'corrected/results.svg',svg+'</svg>\n')
}

