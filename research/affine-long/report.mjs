// Verify the primary comparison before writing any figures.
import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import assert from 'node:assert/strict'
import {fileURLToPath} from 'node:url'
const root=fileURLToPath(new URL('.',import.meta.url)), file=process.argv[2]??root+'sweep.jsonl'
const data=readFileSync(file,'utf8').trim().split('\n').map(JSON.parse)
const manifest=JSON.parse(readFileSync(root+'sources.json')).prompts
const nums=Object.keys(manifest).map(Number)
const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b)
const round=x=>+x.toFixed(3)
const summary=r=>({
  first_s:round(r.first/1000),input_tps:round(1000*r.n/r.first),
  output_tps:round(1000*(r.tokens.length-1)/(r.ms-r.first)),request_s:round(r.ms/1000),
  peak_GB:round(r.peak/1e9),output:r.tokens.length,
  names:/httplib/i.test(r.text)&&/nlohmann\s*::\s*json/i.test(r.text)
})
const out=file.slice(0,file.lastIndexOf('/')+1)
const load=name=>readFileSync(out+name+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
const repeat=load('repeat'),stock=load('stock')
const all=[...data,...repeat,...stock]
for(const [i,r] of all.entries()){
  assert(i===0||all[i-1].end<=r.begin,'worker overlap')
  assert(r.end>r.begin&&r.first>0&&r.ms>r.first&&r.peak>0&&r.tokens.length>1&&r.tokens.length<=r.limit)
  assert.equal(r.ids,manifest[r.n].ids)
  assert.equal(r.limit,32)
}
assert.equal(data.length,2*nums.length)
assert.deepEqual(repeat.map(r=>r.arm+'/'+r.n),['mlx/32768','control/2048','mojo/2048','mojo/2048','control/2048'])
assert.equal(stock.length,nums.length-1)
const rows=nums.map(n=>{
  const mojo=data.find(r=>r.n===n&&r.arm==='mojo')
  const initial=data.find(r=>r.n===n&&r.arm==='mlx')
  const mlx=[repeat[0],...stock].find(r=>r.n===n&&r.arm==='mlx')
  assert(mojo&&initial&&mlx)
  return {n,mojo:summary(mojo),initial:summary(initial),mlx:summary(mlx),
    initial_saved_pct:round(100*(1-mojo.first/initial.first)),ttft_saved_pct:round(100*(1-mojo.first/mlx.first)),
    first_token_equal:mojo.tokens[0]===mlx.tokens[0],same_reply:same(mojo.tokens,mlx.tokens),
    stock_reproduced:same(mlx.tokens,initial.tokens)}
})
const stats={power:[...new Set(all.map(r=>r.power))],pressureAfter:[...new Set(all.map(r=>r.after))],
  initialWins:rows.filter(r=>r.initial_saved_pct>0).length,ttftWins:rows.filter(r=>r.ttft_saved_pct>0).length,
  match:rows.filter(r=>r.same_reply).length,firstMatch:rows.filter(r=>r.first_token_equal).length,rows,
  control2:[[1,2],[4,3]].map(([i,j])=>{
    const a=repeat[i],b=repeat[j]
    return {control:summary(a),mojo:summary(b),ttft_saved_pct:round(100*(1-b.first/a.first)),
      request_saved_pct:round(100*(1-b.ms/a.ms)),same_reply:same(a.tokens,b.tokens)}
  })}
writeFileSync(out+'stats.json',JSON.stringify(stats,null,2)+'\n')
console.log(JSON.stringify(stats,null,2))

const navy='#122940',ink='#324c62',muted='#546e80',grid='#d8e1e7',green='#007967',blue='#3357bd'
const colors={mojo:green,mlx:blue,initial:muted}
const fmt=n=>n<1024?n:n/1024+'K'
const W=1360
let s=''
function label(x,y,t,size=19,fill=ink,bold=400,anchor='start'){
  s+='<text x="'+x+'" y="'+y+'" font-size="'+size+'" font-weight="'+bold+'" fill="'+fill+'" text-anchor="'+anchor+'">'+t+'</text>'
}
function line(x,y,u,v,c=grid,w=1){s+='<path d="M'+x+','+y+' L'+u+','+v+'" stroke="'+c+'" stroke-width="'+w+'" stroke-linecap="round"/>'}
function dot(x,y,c){s+='<circle cx="'+x+'" cy="'+y+'" r="6" fill="'+c+'" stroke="white" stroke-width="1.5"/>'}
function header(title,sub,stock=true){
  s=''
  label(55,48,'APPLE M4    /    QWEN3.5-4B    /    MLX 4-BIT',17,muted,700)
  label(55,101,title,38,navy,700)
  label(55,142,sub,20,muted)
  dot(935,43,green);label(951,50,'Mojo + Metal',18,green,700)
  if(stock){dot(1119,43,blue);label(1135,50,"Stock MLX-LM",18,blue,700)}
}
function save(name,h){
  const svg='<svg xmlns="http://www.w3.org/2000/svg" width="'+W+'" height="'+h+'" font-family="Helvetica Neue, Helvetica, sans-serif"><rect width="100%" height="100%" fill="#fafcfd"/>'+s+'</svg>'
  writeFileSync(out+name+'.svg',svg)
  execFileSync('rsvg-convert',['-w','1800','-o',out+name+'.png',out+name+'.svg'])
}
header('How long until the first token?', 'Each row shows one Mojo run and both stock runs on the same prompt. Time saved uses the stock repeat.')
label(55,204,'Input',19,navy,700)
label(160,204,'Seconds  /  log scale',18,muted,600)
label(795,204,'Mojo',19,green,700,'end')
label(950,204,'MLX repeat',19,blue,700,'end')
label(1110,204,'MLX first',19,muted,700,'end')
label(1292,204,'Time saved',19,navy,700,'end')
const max=Math.max(...rows.flatMap(r=>[r.mojo.first_s,r.mlx.first_s,r.initial.first_s])),lo=.25,hi=max*1.25
const x=t=>160+500*Math.log(t/lo)/Math.log(hi/lo)
for(const tick of [.25,1,3,10,30,100,300,1000,3000,10000].filter(t=>t<=hi)){
  line(x(tick),227,x(tick),763);label(x(tick),792,tick,16,muted,400,'middle')
}
rows.forEach((r,i)=>{
  const y=254+i*60
  line(55,y+28,1300,y+28)
  label(55,y+7,fmt(r.n),21,navy,700)
  line(x(r.mojo.first_s),y-6,x(r.mlx.first_s),y+6,'#a5b7c6',3)
  for(const [arm,right] of [['mojo',795],['mlx',950],['initial',1110]]){
    const a=r[arm].first_s,c=colors[arm]
    if(arm!=='initial')dot(x(a),y+(arm==='mojo'?-6:6),c)
    label(right,y+7,a.toFixed(2)+' s',20,c,arm==='initial'?400:600,'end')
  }
  const p=r.ttft_saved_pct
  label(1292,y+7,(p>0?'+':'')+p.toFixed(1)+'%',21,p>0?green:'#b54726',700,'end')
})
label(55,839,'The first stock pass saw memory pressure at 32K and 64K. The plotted dots compare Mojo with the complete stock repeat.',18,ink)
label(55,870,'Time saved = 1 − Mojo time / stock repeat time. Negative values mean a longer wait. Loading and warmup excluded.',18,ink)
label(55,901,'Single sequence  ·  32-token reply cap  ·  Low Power Mode  ·  one benchmark worker at a time  ·  K = 1,024 tokens',17,muted)
save('latency',932)
header('How the workload scales', 'Mojo versus the stock repeat. Input rate includes tokenization and first output. Lower memory is better.')
function chart(i,key,title,unit,step){
  const left=134,w=936,top=230+i*260,h=150
  const limit=step*Math.ceil(Math.max(...rows.flatMap(r=>[r.mojo[key],r.mlx[key]]))/step)
  const tx=j=>left+w*j/(rows.length-1),ty=v=>top+h*(1-v/limit)
  label(55,top-25,title,23,navy,700)
  for(let j=0;j<=2;j++){
    let value=j*limit/2
    label(left-20,ty(value)+6,value,17,muted,400,'end');line(left,ty(value),left+w,ty(value))
  }
  rows.forEach((r,j)=>label(tx(j),top+h+28,fmt(r.n),17,muted,500,'middle'))
  const ends=['mojo','mlx'].sort((a,b)=>rows.at(-1)[b][key]-rows.at(-1)[a][key])
  ends.forEach((a,k)=>{
    rows.forEach((r,j)=>{
      if(j)line(tx(j-1),ty(rows[j-1][a][key]),tx(j),ty(r[a][key]),colors[a],3)
    })
    rows.forEach((r,j)=>dot(tx(j),ty(r[a][key]),colors[a]))
    label(1120,top+62+36*k,rows.at(-1)[a][key].toFixed(2)+' '+unit,20,colors[a],700)
  })
  label(1120,top+26,'AT 64K',15,muted,600)
}
chart(0,'input_tps','Effective input tokens per second','tok/s',50)
chart(1,'peak_GB','Peak process footprint in decimal GB','GB',2)
chart(2,'output_tps','Generation after the first token','tok/s',5)
label(55,993,'Low Power Mode  ·  K = 1,024 tokens  ·  one measured request per point  ·  short replies give noisy decode rates',18,muted)
save('scaling',1024)

const long=data.find(r=>r.n===65536&&r.arm==='mojo')
const rates=long.progress.map(([n,t],i,p)=>{
  const [start,elapsed]=p[i-1]??[0,0]
  assert.equal(n-start,2048)
  return (n-start)/(t-elapsed)
})
assert.equal(rates.length,32)
header('What happens inside a single 64K prompt?', 'Each bar measures the next 2,048 input tokens in the same Mojo request. No prefix reuse between requests.',false)
const peak=Math.ceil(Math.max(...rates)/20)*20
const y=v=>585-v/peak*340
for(let i=0;i<=4;i++){
  const v=i*peak/4
  line(116,y(v),1292,y(v));label(94,y(v)+6,v,17,muted,400,'end')
}
label(55,206,'Effective input tokens per second',22,navy,700)
rates.forEach((r,i)=>{
  const x=120+36.6*i
  s+='<rect x="'+x+'" y="'+y(r)+'" width="30" height="'+(585-y(r))+'" rx="3" fill="'+green+'"/>'
  if(i===0||i%4===3){
    label(x+15,y(r)-10,Math.round(r),17,green,700,'middle')
    label(x+15,616,(i+1)*2+'K',16,ink,500,'middle')
  }
})
label(55,669,'Position reached in the input. The first interval includes tokenization. The last includes first-token selection.',18,muted)
label(55,704,'Full attention reads a growing prefix. This timing includes all layers, draft work, host overhead and system load.',18,muted)
save('chunks',745)
