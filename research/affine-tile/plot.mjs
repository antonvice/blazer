import {readFileSync,writeFileSync} from 'node:fs'
const path=f=>process.argv[2]?process.argv[2]+'/'+f:new URL(f,import.meta.url)
const stats=JSON.parse(readFileSync(path('stats.json')))
const rows=readFileSync(path('chats.jsonl'),'utf8').trim().split('\n').map(JSON.parse).filter(r=>r.index!=null)
const arms=['gemv','tiled','mlx'], colors=['#8c99aa','#007c70','#6a50c3']
const frame=h=>`<svg xmlns="http://www.w3.org/2000/svg" width="1180" height="${h}" viewBox="0 0 1180 ${h}"><rect width="1180" height="${h}" fill="#f7f9fc"/><g font-family="Helvetica Neue,Arial,sans-serif" fill="#172941">`
let svg=frame(762)
function label(x,y,s,size=15,bold=400,color='#172941',anchor='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+bold+'" fill="'+color+'" text-anchor="'+anchor+'">'+s+'</text>'
}
label(42,46,'How much time did tiled prefill save?',30,700)
label(42,76,'Apple M4   /   Qwen3.5-4B   /   12 paired chats   /   20–120 input tokens   /   32 generated tokens   /   lower is faster',17)
for(const [i,title] of ['Previous Mojo','Tiled Mojo','MLX-LM'].entries()){
  const x=765+i*130
  svg+='<circle cx="'+x+'" cy="37" r="5" fill="'+colors[i]+'"/>'
  label(x+11,42,title,14,600)
}
for(const [col,bits] of [4,2].entries()){
  const x=42+col*562
  label(x,123,bits+'-bit  ·  '+stats[bits].workers.tiled.correct+'/12 short answers correct with tiled Mojo',19,700)
  for(const [i,key] of ['first','ms'].entries()){
    const y=141+i*273, max=i?4100:2400
    svg+='<rect x="'+x+'" y="'+y+'" width="535" height="257" rx="12" fill="white" stroke="#e2e7ed"/>'
    label(x+18,y+30,i?'Full reply':'First token',17,700)
    label(x+517,y+30,'Median across chats',13,400,'#536278','end')
    for(const [j,arm] of arms.entries()){
      const v=Math.round(stats[bits].workers[arm][key]),yy=y+58+26*j
      label(x+18,yy,['Previous','Tiled','MLX-LM'][j],14,j===1?700:400)
      svg+='<rect x="'+(x+97)+'" y="'+(yy-13)+'" width="'+(v*327/(i?3200:1100))+'" height="15" rx="3" fill="'+colors[j]+'"/>'
      label(x+517,yy,v+' ms',15,600,'#172941','end')
    }
    const pairs=Object.values(Object.groupBy(rows.filter(r=>r.bits===bits),r=>r.index)).sort((a,b)=>a[0].input-b[0].input)
    label(x+18,y+144,'Each chat, sorted by input length',13,500)
    for(const [j,pair] of pairs.entries()){
      const xx=x+35+j*42
      const ys=arms.map(a=>y+217-65*pair.find(r=>r.arm===a)[key]/max)
      svg+='<path d="M'+xx+' '+Math.min(...ys)+' V'+Math.max(...ys)+'" stroke="#ccd5df" stroke-width="2"/>'
      ys.forEach((cy,z)=>{svg+='<circle cx="'+(xx+(z-1)*5)+'" cy="'+cy+'" r="3.8" fill="'+colors[z]+'"/>'})
      label(xx,y+239,pair[0].input,12,400,'#536278','middle')
    }
  }
}
label(42,714,'One warmed model at a time with three rotating launch orders. Dots show individual times on a common scale per row.',15)
if(Object.values(stats[2].workers).every(w=>!w.correct))
  label(42,740,'The 2-bit conversion failed the short-answer checks in every engine. Treat those speeds as diagnostic only.',15,600)
writeFileSync(path('chats.svg'),svg+'</g></svg>\n')

svg=frame(505)
label(42,47,'Mojo matrix tiles vs stock MLX',30,700)
label(42,78,'Time saved on four packed projections   /   layer 0   /   16 timings per operator   /   higher is better',17)
for(const [j,b] of [4,2].entries()){
  const y=235+j*160
  label(42,y-65,b+'-bit',21,700)
  label(42,y-40,'vs MLX',14)
  svg+=`<path d="M130 ${y} H1140" stroke="#bfcbd4"/>`
  for(const [i,[m,v]] of Object.entries(stats[b].saved).entries()){
    const x=163+59*i
    const active=(m>=15&&m<=(b===2?24:16))||(m>=33&&m<=48)
    if(active){
      const h=Math.min(103,5*Math.abs(v)),color=v>=0?'#007c70':'#b44329'
      svg+=`<rect x="${x-19}" y="${y-h}" width="38" height="${h}" rx="2" fill="${color}"/>`
      label(x,y-h-8,v.toFixed(1)+'%',14,600,color,'middle')
    }else label(x,y-10,'MLX',13,500,'#8090a0','middle')
    label(x,y+23,m,15,500,'#172941','middle')
  }
}
label(42,456,'Input tokens per projection. MLX marks lengths where the operator keeps the stock implementation.',15)
label(42,481,'Each bar compares sums of median times for gate, down, recurrent input and output. All 136 output arrays matched stock MLX.',15)
writeFileSync(path('operator.svg'),svg+'</g></svg>\n')
