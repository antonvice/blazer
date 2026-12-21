// Run with a validated results folder. All paired times use the same task and round.
import fs from 'node:fs'
const dir=process.argv[2]
const read=f=>JSON.parse(fs.readFileSync(dir+'/'+f+'.json','utf8'))
const s=read('summary')
const ink='#142e44', teal='#00796f', dim='#50697c', grid='#dae4eb', purple='#6550ab', rust='#ad4a20'
let svg=[]
const line=(x,y,u,v,c=grid,w=1)=>svg.push('<path d="M'+x+' '+y+' L'+u+' '+v+'" stroke="'+c+'" stroke-width="'+w+'"/>')
const dot=(x,y,c)=>svg.push('<circle cx="'+x+'" cy="'+y+'" r="4.3" fill="'+c+'" stroke="white" stroke-width="1.1"/>')
const label=(x,y,t,n=16,c=ink,bold=false,a='start')=>svg.push('<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+c+'" font-weight="'+(bold?700:400)+'" text-anchor="'+a+'">'+t+'</text>')
const pct=x=>(x>0?'+':'')+x.toFixed(Math.abs(x)<0.1?2:1)+'%'
function begin(title,sub,h,tag='Q4_K_M') {
  svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="'+h+'"><rect width="100%" height="100%" fill="white"/><g font-family="Helvetica Neue,Arial,sans-serif">']
  label(42,38,'QWEN3.5-4B    /    APPLE M4    /    '+tag,14,teal,true)
  label(42,78,title,30,ink,true)
  label(42,109,sub,17,dim)
}
function save(name){
  fs.writeFileSync(dir+'/'+name+'.svg',svg.join('\n')+'\n</g></svg>\n')
}
function plot(name,title,subtitle,rows,foot,step=10){
  const all=rows.flatMap(r=>r.values)
  const low=Math.floor(Math.min(-step,...all)/step)*step, high=Math.ceil(Math.max(step,...all)/step)*step
  const x=t=>345+510*(t-low)/(high-low)
  const h=rows.length*61+305
  begin(title,subtitle,h)
  label(43,156,'Comparison',15,dim,true)
  label(955,156,'Time',15,dim,true,'end')
  label(1074,156,'Wins',15,dim,true,'end')
  const stride=(high-low)/step>10?step*2:step
  for(let t=low;t<=high;t+=step){
    if(t%stride!==0) continue
    line(x(t),173,x(t),h-126,t===0?ink:grid,t===0?1.7:1)
    label(x(t),h-101,t+'%',13,t===0?ink:dim,false,'middle')
  }
  rows.forEach(({title,detail,values,center,wins,c},i)=>{
    const y=205+i*61
    label(42,y-3,title,17,c,true)
    label(42,y+18,detail,14,dim)
    line(x(Math.min(...values)),y,x(Math.max(...values)),y,c,1.5)
    values.forEach((v,j)=>dot(x(v),y+((j%3)-1)*6,c))
    line(x(center),y-14,x(center),y+14,c,3.5)
    label(955,y+6,pct(center),18,c,true,'end')
    label(1074,y+6,wins+' / '+values.length,17,ink,false,'end')
  })
  line(42,h-79,1078,h-79)
  label(42,h-49,foot,16,ink,true)
  label(42,h-23,'Dots are matched observations. The short vertical marks are medians. Negative time changes are faster.',15,dim)
  save(name)
}
function request(test,arm,title,detail,c,ref='stock-q4'){
  const r=s[test].arms[arm].vs[ref]
  return {title,detail,c,values:r.pairs.map(p=>p.time),center:r.time,wins:r.wins}
}
if(s.chat?.arms?.['mtp1-q6-q4']){
  const kernel=read('kernel').kernel
  const stock='stock-fresh-q4',kv='mtp1-kv-q4',four='mtp1-q6-q4',early='mtp1-early-q4'
  const rowPairs=(a,b,k,title,c,blocks=[s.chat,s.held])=>blocks.filter(Boolean).map((block,i)=>{
    const r=block.pairs[a+'_vs_'+b][k]
    return {title,detail:['Original chats','Second set','New chats · two servers'][i]+' · '+block.cap+' tokens',c,
      values:r.changes,center:r.pct,wins:r.wins}
  })
  plot('requests','Does the Mojo projection improve the whole reply?',
    'Same prompts and rotation. Verification includes the whole target model. Full time includes the prompt.',[
      ...rowPairs(four,kv,'verify','Verification vs compact',teal),
      ...rowPairs(four,kv,'ms','Full reply vs compact',teal),
      ...rowPairs(kv,stock,'ms','Compact vs llama.cpp',ink),
      ...rowPairs(four,stock,'ttft_ms','Q6 first text vs llama.cpp',rust),
      ...rowPairs(four,stock,'ms','Mojo Q6 vs llama.cpp',purple)],
    'Compact MTP uses the stock projection. Mojo Q6 changes only the two-position projection in compact MTP.',20)
  const fast=[s.latency,s.latency2]
  plot('first','How soon did the first text appear?',
    'The first two rows change when draft work starts. The other rows change one prompt setting in compact MTP.',[
      ...rowPairs(early,four,'ttft_ms','Publish before draft fill',purple),
      ...rowPairs('mtp1-batch-q4',kv,'ttft_ms','Batch and microbatch 128',teal,[...fast,s.batch128]),
      ...rowPairs('mtp1-gdn-q4',kv,'ttft_ms','Eight GDN groups',ink,fast),
      ...rowPairs('mtp1-nofa-q4',kv,'ttft_ms','Flash attention off',rust,fast)],
    'Each row covers four prompts over four rounds. The four-token tests measure startup only.',25)
  const confirmation=read('confirm')
  begin('Two-token Q6_K projection on the M4',
    'Initial screen on the explanation prompt. Each time summarizes 120 trials across four launches.',876)
  for(const [x,t] of [[42,'Projection'],[285,'Rows × lane width'],[810,'Median'],[935,'Paired Δ'],[1040,'Wins']])
    label(x,155,t,15,dim,true,x<500?'start':'end')
  const modes=[['stock2','—'],['four','4 × 4'],['compact','4 × 2'],['tiled','2 × 4'],['narrow','2 × 2'],
    ['pair2','1 × 2'],['pair4','1 × 4'],['stock1','—'],['first','4 × 4'],['single','2 × 4']]
  modes.forEach(([k,tile],i)=>{
    const {ms,wins,pct:p}=kernel[k],ref=k.startsWith('stock')
    const y=192+42*i+(i>=7?16:0),c=ref?ink:p<0?teal:dim
    label(42,y,(i<7?'Pair':'Single')+' · '+(ref?'llama.cpp':'Mojo '+k),17,c,true)
    label(285,y,tile,16,c)
    line(425,y-6,425+ms*8.6,y-6,c,12)
    label(810,y,ms.toFixed(2)+' ms',17,c,true,'end')
    label(935,y,ref?'ref':pct(p),17,c,true,'end')
    label(1040,y,ref?'—':wins+' / 4',16,c,false,'end')
  })
  line(42,468,1070,468)
  line(42,618,1070,618)
  label(42,654,'Independent check on three other prompts',22,ink,true)
  label(42,683,'Just the selected four-row pair and stock, in alternating order. Each dot represents 40 timing pairs.',16,dim)
  const deltas=confirmation.trials.map(t=>t.pct)
  const tick=Math.max(2,Math.ceil(Math.max(...deltas.map(Math.abs))/3))
  const lo=Math.min(-1,Math.floor(Math.min(...deltas)/tick))*tick
  const hi=Math.max(1,Math.ceil(Math.max(...deltas)/tick))*tick
  const cx=t=>365+470*(t-lo)/(hi-lo)
  for(let t=lo;t<=hi;t+=tick){
    line(cx(t),708,cx(t),779,t?grid:ink)
    label(cx(t),801,t+'%',14,dim,false,'middle')
  }
  label(42,735,'Mojo four vs llama.cpp',17,rust,true)
  label(42,758,'Edit · extraction · YAML',15,dim)
  confirmation.trials.forEach(({pct:p},i)=>dot(cx(p),732+(i%3)*11,rust))
  line(cx(confirmation.pct),718,cx(confirmation.pct),768,rust,3)
  label(935,749,pct(confirmation.pct),17,rust,true,'end')
  label(1040,749,confirmation.wins+' / 6',16,ink,false,'end')
  label(42,842,'Negative time changes are faster. Wins count launches with a lower median paired time than the matching reference.',15,dim)
  save('kernel')

  begin('Four chats, two precision settings','Warm streaming requests · 24 generated tokens · median elapsed times and decode rates',663,'METAL')
  const bf=read('bf16').arms
  const sections=[
    ['Q4_K_M  ·  four servers in rotation  ·  16 requests each',s.chat.arms,
      [['llama.cpp',stock,ink],['Compact MTP',kv,teal],['Compact + Mojo Q6',four,purple],['Mojo Q6 + early text',early,rust]]],
    ['BF16  ·  forward and reverse  ·  16 requests each',bf,
      [['llama.cpp','stock-bf16',ink],['Native Mojo graph','native-bf16',teal],['Modular MAX','max-bf16',purple]]]]
  sections.forEach(([name,arms,items],j)=>{
    const top=j?391:154
    label(42,top,name,17,ink,true)
    for(const [x,t] of [[712,'First text'],[897,'Complete'],[1065,'Decode']])label(x,top,t,15,dim,true,'end')
    line(42,top+13,1075,top+13)
    items.forEach(([title,k,c],i)=>{
      const y=top+45+43*i, {ttft_ms,ms,decode_tps}=arms[k]
      label(42,y,title,17,c,true)
      line(273,y-6,273+.05*ms,y-6,'#c5d6e0',17)
      line(273,y-6,273+.05*ttft_ms,y-6,c,17)
      label(712,y,Math.round(ttft_ms)+' ms',17,c,true,'end')
      label(897,y,(ms/1000).toFixed(2)+' s',17,c,true,'end')
      label(1065,y,decode_tps.toFixed(2)+' tok/s',17,c,true,'end')
    })
  })
  line(42,560,1075,560)
  label(42,593,'Compare within each section. MAX ran BF16 only. Its text matched llama.cpp on '+bf['max-bf16'].matches+' of 16 requests.',16,ink,true)
  label(42,624,'Color shows time to first text. The pale bar extends to completion. BF16 uses ordinary decoding throughout.',15,dim)
  save('engines')
}else if(s.final?.pairs?.['mtp1-kv-q4_vs_stock-fresh-q4']){
  const row=(block,pair,k,title,detail,c)=>{
    const r=block.pairs[pair][k]
    return {title,detail,c,values:r.changes,center:r.pct,wins:r.wins}
  }
  const both=[s.final,s.repeat].filter(Boolean)
  const compare=(ref,k,title,c)=>{
    const rows=both.map((b,i)=>row(b,'mtp1-kv-q4_vs_'+ref,k,title,
      (i?'Second set':'Original chats')+' · '+b.cap+' tokens',c))
    if(ref==='stock-fresh-q4' && s.live)rows.push(row(s.live,'mtp1-kv-q4_vs_'+ref,k,title,'Public CLI · 64 tokens',c))
    return rows
  }
  plot('requests','Compact MTP against tuned llama.cpp',
    'Both servers skip checkpoints. Four prompts per set, four rotations in the main study and two for the public CLI.',[
      ...compare('stock-fresh-q4','ttft_ms','First text vs stock',rust),
      ...compare('stock-fresh-q4','ms','Full request vs stock',teal),
      ...compare('mtp1-fresh-q4','ms','Full request vs full MTP',purple),
      ...compare('mtp1-short-q4','ms','Adding Mojo cache updates',ink)],
    'The last two comparisons use the same Q4_K_M draft model. The last row pair isolates the cache change.',20)
  const split=[s.chat,s.held].map((b,i)=>row(b,'mtp1-fresh-q4_vs_mtp1-small-q4','ttft_ms',
    'Skip checkpoints · first text',i?'Second set · 24 tokens':'Original chats · 24 tokens',purple))
  plot('stages','Where did the time go?',
    'The first two rows isolate prompt scheduling. The others compare compact and full MTP with checkpoints off.',[
      ...split,...compare('mtp1-fresh-q4','draft','Draft step',teal),
      ...compare('mtp1-fresh-q4','verify','Target verification',ink)],
    'Each request contributes its median draft and verification time. The draft timer may include a previous GPU wait.',20)
  const {footprint:f}=read('bandwidth')
  begin('Which weights do we still need to read?',
    'Quantized matrix bytes per graph on a 48-token prompt. The two-token verification pass still uses the full target.',615)
  const parts=[['prompt','Process prompt'],['draft','Propose a token'],['update','Update draft cache'],['verify','Verify both tokens']]
  dot(294,156,dim); label(308,161,'Standard MTP',16,dim,true)
  dot(554,156,teal); label(568,161,'Fresh + compact MTP',16,teal,true)
  label(1075,161,'Savings',16,ink,true,'end')
  for(const [i,[k,title]] of parts.entries()){
    const y=218+i*86
    label(43,y+5,title,17,ink,true)
    const a=f.control[k], b=f.kv[k]
    for(const [n,dy,c] of [[a,-13,dim],[b,13,teal]]){
      const end=283+554*n/f.control.prompt
      line(283,y+dy,end,y+dy,c,16)
      label(end+12,y+dy+5,(n/1e6).toFixed(1)+' MB',16,c,true)
    }
    label(1075,y+5,(100*(1-b/a)).toFixed(1)+'%',18,ink,true,'end')
  }
  line(42,530,1078,530)
  label(42,561,'One proposal, verification and update touch '+(f.kv.step/1e9).toFixed(2)+' GB of weights, down from '+(f.control.step/1e9).toFixed(2)+' GB.',17,teal,true)
  label(42,589,'Each active matrix counts once per use. Hardware caching and repeated reads can change physical memory traffic.',15,dim)
  save('weights')
}else if(s.chat && s.held){
  const row=(block,pair,metric,title,c)=>{
    const r=block.pairs[pair][metric]
    return {title,c,detail:(block.cap===24?'Original chats':'Second set')+' · '+block.cap+' tokens',
      values:r.changes,center:r.pct,wins:r.wins}
  }
  const mtp=[s.chat,s.held], vsMtp='mtp1-mojo-q4_vs_mtp1-small-q4'
  const timing=(metric,title,c)=>mtp.map(b=>row(b,vsMtp,metric,title,c))
  plot('verification','Where did the time change with Mojo MTP?',
    'Relative to standard MTP using the same one-token draft head. Each point is a matched request.',[
      ...timing('first','First text',purple),...timing('verify','Two-token verification',teal),
      ...timing('time','Full request',ink)],
    'Verification includes every layer of the target model. Each request contributes its median two-token pass.')
  if(s.chat1 && s.held1){
    const plain=[s.chat1,s.held1]
    plot('requests','Mojo inside the Metal command stream',
      'Full request time against plain stock llama.cpp. Each comparison covers four prompts in three orders.',[
        ...plain.map(b=>row(b,'native-q4_vs_stock-q4','time','Native build',ink)),
        ...plain.map(b=>row(b,'mojo-q4_vs_stock-q4','time','Mojo single-token',teal)),
        ...mtp.map(b=>row(b,'mtp1-small-q4_vs_stock-q4','time','Standard MTP',rust)),
        ...mtp.map(b=>row(b,'mtp1-mojo-q4_vs_stock-q4','time','Mojo two-token MTP',purple))],
      'Ordinary decode and MTP used separate stock controls. The target is at least 10 wins per 12 pairs.')
  }
}
if(s.overlap){
  plot('requests','How often did we beat stock llama.cpp?',
    'Full request time relative to stock. Each row includes four conversations in three orders. All prefixes were checked.',[
    request('sample','gpu-q4','GPU greedy sampling','Original chats · 24 tokens',teal),
    request('pipe','async-q4','GPU token feedback','Original chats · 24 tokens',purple),
    request('validate','async-q4','Feedback with a scheduler wait','Second set · 32 tokens',purple),
    request('speculate','mtp1-small-q4','One-token MTP','Original chats · 24 tokens',rust),
    request('speculate','mtp1-gpu-q4','MTP + GPU sampling','Two-row Metal path · 24 tokens',rust),
    request('final','async-q4','Input snapshot','New chats · 32 tokens',purple),
    request('overlap','native-q4','Unchanged native build','New chats · 32 tokens',ink),
    request('overlap','async-q4','Asynchronous feedback','New chats · 32 tokens',teal),
    ...(s.longer ? [request('longer','native-q4','Unchanged native build','Original chats · 64 tokens',ink),
      request('longer','async-q4','Asynchronous feedback','Original chats · 64 tokens',teal)] : [])],
    'The promotion target is at least 10 wins in 12 pairs against both stock and the unchanged native build.')
  const f=s.overlap
  const data=fs.readFileSync(dir+'/requests.jsonl','utf8').trim().split('\n').map(JSON.parse).filter(r=>r.test==='overlap')
  const arms=['stock-q4','native-q4','async-q4']
  const width=636/Math.max(...data.map(r=>r.ms))
  begin('Time to first text and generation on new chats','Median total time for 32 tokens. Dark segment shows median time to first text. Each bar covers three requests.',762)
  for(const [i,name] of ['Stock llama.cpp','Native build','Asynchronous feedback'].entries()){
    const x=245+i*222,c=[dim,purple,teal][i]
    dot(x,150,c); label(x+14,155,name,16,c,true)
  }
  label(1074,155,'Total',16,dim,true,'end')
  const median=v=>v.sort((a,b)=>a-b)[1]
  for(const [i,[task,title]] of Object.entries({coffee:'Coffee',guest:'Overnight guest',cloud:'Floating clouds',note:'Apology text'}).entries()){
    const y=233+119*i
    label(43,y+4,title,18,ink,true)
    arms.forEach((arm,j)=>{
      const a=data.filter(r=>r.task===task && r.arm===arm), c=[dim,purple,teal][j]
      const total=median(a.map(r=>r.ms)),first=median(a.map(r=>r.ttft_ms))
      const yh=y+(j-1)*29
      line(242,yh,242+total*width,yh,c,18)
      line(242,yh,242+first*width,yh,ink,18)
      label(1074,yh+5,(total/1000).toFixed(2)+' s',17,c,true,'end')
    })
  }
  line(42,657,1078,657)
  label(42,693,'The server submitted the next pass before the previous token was ready in '+f.in_flight+' of '+f.pairs_submitted+' measured pairs.',17,teal,true)
  label(42,727,'This counts overlapping submission and execution. The generated tokens still depend on one another.',16,dim)
  save('chats')
}
if(fs.existsSync(dir+'/tile/summary.json')){
  const first=read('tile/summary')
  const rows=[]
  const variants=[['decoded','Previous Mojo kernel'],['tile','Two rows per SIMD group'],['mask','Scaled high nibble'],['both','Two rows + scaled nibble']]
  if(fs.existsSync(dir+'/repeat/summary.json')) variants.push(['both','Combined changes · repeat',read('repeat/summary')])
  for(const [k,title,g=first] of variants){
    for(const n of [1,8]){
      const key=k+n+'_vs_stock'+n
      rows.push({title,detail:n===1?'One operation per wait':'Eight queued per wait',c:n===1?ink:teal,
        values:g.runs.map(r=>100*(r.ratios[key]-1)),center:g.pairs[key].pct,wins:g.pairs[key].wins})
    }
  }
  plot('kernel','Two-token Mojo kernel versus stock Metal',
    'One captured gate, up and SwiGLU operation. Each dot is one process with 40 interleaved timing sets.',rows,
    'All versions read the same original Q4_K blocks. The comparison excludes drafting and other model layers.',5)
}
