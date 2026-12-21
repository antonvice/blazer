// Regenerate the figures from the validated local measurements.
import fs from 'node:fs'
const dir=process.argv[2]
const read=f=>JSON.parse(fs.readFileSync(dir+'/'+f+'.json'))
const summary=read('summary'),policy=read('policy')
const stock='stock-fresh-q4',fixed='mtp3-kv-q4',cost='mtp3-cost-q4'
const ink='#102f43',gray='#596f80',blue='#4265ac',green='#007267',orange='#ad4820',line='#dae5ec'
const tasks={week:'Advice',radio:'Fiction',rivers:'Chinese'}
const engines=[stock,fixed,cost],colors=[gray,blue,green]
const names=['llama.cpp','Fixed depth 3','Cost-aware']
const pct=x=>(x>0?'+':'')+x.toFixed(Math.abs(x)<0.05?2:1)+'%'
let body
function text(x,y,s,size=16,color=ink,bold=false,anchor='start'){
  body+='<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" font-size="'+size+'" fill="'+color+'" font-weight="'+(bold?700:400)+'">'+s+'</text>\n'
}
function bar(x,y,w,h,color){
  body+='<rect x="'+x+'" y="'+y+'" width="'+w+'" height="'+h+'" fill="'+color+'"/>\n'
}
function rule(y){bar(40,y,1040,1,line)}
function start(h,title,detail){
  body='<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="'+h+'"><g font-family="Helvetica Neue,Arial,sans-serif">\n'
  bar(0,0,1120,h,'white')
  text(40,38,'QWEN3.5-4B    /    Q4_K_M    /    APPLE M4',14,green,true)
  text(40,81,title,31,ink,true)
  text(40,115,detail,17,gray)
}
function save(file){
  if(/NaN|undefined|Infinity/.test(body))throw Error('invalid plot '+file)
  fs.writeFileSync(dir+'/'+file+'.svg',body+'</g></svg>\n')
}
function delta(x,y,v){
  text(x,y,pct(v),18,v>=0?green:orange,true)
}
if(summary.repeated){
  const d=summary.repeated.all.data
  const pairs=summary.repeated.all.fixed.pairs
  const max=Math.ceil(Math.max(...pairs.map(r=>Math.abs(r.ms)))/10)*10
  start(605,'When did fixed depth three finish sooner?',
    'Time saved versus ordinary llama.cpp, including the wait for first text. Each pair of bars represents two runs.')
  const rate=a=>d[a].pooledTps.toFixed(2)
  text(40,157,'Pooled decode',16,gray)
  text(180,157,rate(stock)+' → '+rate(fixed)+' tokens/s',18,ink,true)
  text(618,157,'Faster in '+pairs.filter(p=>p.ms<0).length+' of '+pairs.length+' comparisons',17,green,true)
  rule(180)
  ;[128,256,512].forEach((n,i)=>{
    const cx=287+i*310
    text(cx,214,n+' tokens',19,ink,true,'middle')
    bar(cx,235,1,270,'#93a4af')
    Object.entries(tasks).forEach(([task,name],j)=>{
      const y=265+92*j
      if(!i)text(40,y+15,name,17,ink,true)
      const group=pairs.filter(r=>r.budget===n && r.task===task)
      group.forEach((p,k)=>{
        const v=-p.ms,w=93*v/max,yy=y+26*k,c=v>=0?green:orange
        bar(cx+Math.min(0,w),yy-13,Math.abs(w),16,c)
        text(cx+w+(v>=0?6:-6),yy,pct(v),15,c,true,v>=0?'start':'end')
      })
    })
  })
  rule(520)
  text(40,554,'Green saves time. Orange takes longer. The upper bar is the pilot run and the lower bar reverses engine order.',16,gray)
  text(40,580,'The two engines shown here kept the same settings across both runs. All 18 paired replies matched exactly.',16,gray)
  save('repeated')
}
if(summary.revised){
  const results=fs.readFileSync(dir+'/requests.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(r=>r.block==='revised')
  const max=Math.max(...results.map(r=>r.decode_tps))
  const lengths=[128,256,512]
  start(785,'Does generation stay fast as replies get longer?',
    'Decode speed in tokens per second after the first visible text. Each cell shows one complete streamed request.')
  engines.forEach((e,i)=>{
    const x=40+i*215
    bar(x,145,23,12,colors[i])
    text(x+34,157,names[i],16,ink,true)
  })
  text(1077,157,'Higher is better',15,gray,false,'end')
  rule(178)
  lengths.forEach((n,i)=>{
    const x=198+i*304
    text(x,212,n+' tokens',19,ink,true)
    Object.entries(tasks).forEach(([task,name],j)=>{
      const y=245+j*95
      if(!i)text(40,y+25,name,17,ink,true)
      engines.forEach((e,k)=>{
        const r=results.find(r=>r.arm===e&&r.task===task&&r.budget===n)
        bar(x,y+k*22-9,199*r.decode_tps/max,13,colors[k])
        text(x+263,y+k*22+3,r.decode_tps.toFixed(2),16,colors[k],true,'end')
      })
    })
  })
  rule(518)
  text(40,557,'Median paired improvement over llama.cpp',22,ink,true)
  const labels=['Fixed 3 · decode','Cost-aware · decode','Fixed 3 · time saved','Cost-aware · time saved']
  labels.forEach((s,j)=>text(40,597+j*33,s,16,ink,true))
  lengths.forEach((n,i)=>{
    const u=summary.revised.byLength[n]
    const values=[u.fixed.decode_tps.pct,u.cost.decode_tps.pct,-u.fixed.ms.pct,-u.cost.ms.pct]
    values.forEach((v,j)=>delta(288+i*304,597+j*33,v))
  })
  rule(718)
  text(40,749,'Three prompts per length. Positive changes favor MTP. Both MTP paths use full-vocabulary verification.',16,gray)
  save('throughput')

  const series=summary.revised.intervals
  const top=5*Math.ceil(Math.max(...Object.values(series).flatMap(s=>Object.values(s).flat()))/5)
  start(576,'Inside a 512-token response',
    'Each point shows client-side tokens per second in one 128-token segment of the same reply. Higher is better.')
  engines.forEach((e,i)=>{
    const x=40+i*215
    bar(x,145,23,12,colors[i])
    text(x+34,157,names[i],16,ink,true)
  })
  const py=v=>437-217*v/top
  Object.entries(tasks).forEach(([task,name],i)=>{
    const px=j=>84+i*349+84*j
    text(px(0),195,name,18,ink,true)
    for(let tick=0;tick<=top;tick+=5){
      bar(px(0),py(tick),253,1,line)
      text(px(0)-14,py(tick)+5,tick,14,gray,false,'end')
    }
    for(let j=0;j<4;j++)text(px(j),461,128*(j+1),15,gray,false,'middle')
    engines.forEach((e,k)=>{
      const v=series[task][e]
      const points=v.map((y,j)=>px(j)+','+py(y)).join(' ')
      body+='<polyline fill="none" stroke="'+colors[k]+'" stroke-width="3" points="'+points+'"/>'
      v.forEach((y,j)=>{body+='<circle cx="'+px(j)+'" cy="'+py(y)+'" r="5" fill="'+colors[k]+'" stroke="white"/>'})
    })
  })
  text(560,498,'Tokens generated by the end of each segment',16,gray,true,'middle')
  rule(519)
  text(40,552,'The first segment excludes first-text latency. For each later segment we count tokens since the previous boundary.',16,gray)
  save('segments')

  start(732,'How did the draft policy change?',
    'The pilot timed each depth separately. The revision shares timing estimates across depths and periodically retries the cap.')
  const p=policy.revised
  text(40,164,'Draft widths over nine requests',20,ink,true)
  const widths=[1,2,3]
  const palette=['#c5d4e0',blue,green]
  widths.forEach((w,i)=>{bar(570+i*166,149,18,14,palette[i]);text(598+i*166,162,w+' token'+(i?'s':''),15)})
  ;['long','revised'].forEach((key,j)=>{
    const counts=policy[key].all,y=191+j*52
    let x=181
    text(40,y+21,['Pilot','Revised'][j],17,ink,true)
    widths.forEach((w,k)=>{
      const c=counts.depths[w],len=c*737/counts.n
      bar(x,y,len,31,palette[k])
      if(len>48)text(x+len/2,y+21,(100*c/counts.n).toFixed(1)+'%',15,k?'white':ink,true,'middle')
      x+=len
    })
    text(1075,y+21,counts.n+' passes',16,gray,true,'end')
  })
  rule(302)
  text(40,342,'Does the first draft score predict acceptance?',22,ink,true)
  text(40,375,'Scores use the top ten draft candidates. The bars show the fraction the target actually accepted.',16,gray)
  p.confidence.forEach(({n,accepted},i)=>{
    const y=416+i*45
    text(40,y+5,['Under 40%','40 to 70%','70 to 90%','90% or more'][i],16,ink,true)
    bar(190,y-12,625,19,'#ecf1f5')
    bar(190,y-12,625*accepted/n,19,green)
    text(900,y+4,(100*accepted/n).toFixed(1)+'%',17,green,true,'end')
    text(1076,y+4,accepted+' / '+n,16,gray,false,'end')
  })
  rule(591)
  text(40,630,'Revised policy compared with fixed depth three',20,ink,true)
  const d=summary.revised.all.data
  text(40,664,'Proposals',16,gray)
  text(40,695,d[cost].drafts+' vs '+d[fixed].drafts,19,ink,true)
  text(365,664,'Accepted drafts',16,gray)
  text(365,695,d[cost].accepted+' vs '+d[fixed].accepted,19,ink,true)
  text(728,664,'Target calls after prefill',16,gray)
  text(728,695,d[cost].targetPasses+' vs '+d[fixed].targetPasses,19,ink,true)
  save('policy')
}
if(summary.shared){
  const {ops,tile}=read('kernel')
  const blocked=!!ops[0].checks.block8
  const keys=['stock','wide16','shared',...(blocked?['block8','block8x2']:['padded','ping'])]
  const labels=['llama.cpp','Registers','Shared',...(blocked?['8 × 8 blocks','Blocks, two buffers']:['Shared + padding','Two buffers'])]
  start(653,'Sharing activations across four SIMD groups',
    'Q4_K gate multiplication with 2,560 inputs and 9,216 outputs. Each bar is the median of 15 timed runs.')
  const rows=ops.filter(o=>o.summary)
  rows.forEach((o,j)=>{
    const x=233+j*288
    text(x,172,o.n+' prompt tokens',18,ink,true)
    const peak=Math.max(...keys.map(k=>o.summary[k].ms))
    keys.forEach((k,i)=>{
      const y=216+45*i
      if(!j)text(40,y,labels[i],17,ink,true)
      const v=o.summary[k].ms
      bar(x,y-14,164*v/peak,16,k===tile?green:i===0?gray:i===1?blue:'#b8cbd9')
      text(x+244,y,v.toFixed(2)+' ms',16,ink,false,'end')
    })
  })
  rule(434)
  const s=summary.shared.all.shared
  text(40,473,labels[keys.indexOf(tile)]+' in the server',21,ink,true)
  text(40,509,'Against fixed depth three with stock Metal, four prompts across four orders, six generated tokens.',16,gray)
  text(40,555,'First text time saved',16,ink,true)
  text(387,555,'Full time saved',16,ink,true)
  text(738,555,'Exact replies',16,ink,true)
  delta(40,587,-s.ttft_ms.pct)
  delta(387,587,-s.ms.pct)
  text(738,587,s.matches+' / '+s.n,18,ink,true)
  text(40,627,'Green identifies the selected shared variant. Bar scales are separate for each prompt length. Shorter is faster.',16,gray)
  save('tiles')
}
