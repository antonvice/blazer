import {readFileSync,writeFileSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
const file=f=>fileURLToPath(new URL(f,import.meta.url))
const s=JSON.parse(readFileSync(file('stats.json'))),w=s.workers
const ink='#122d43',text='#50677a',mojo='#007360',mlx='#465eae',line='#dce6ef'
let svg
function txt(x,y,v,n=18,c=ink,b=500,a='start'){
  svg+='<text x="'+x+'" y="'+y+'" font-size="'+n+'" fill="'+c+'" font-weight="'+b+'" text-anchor="'+a+'">'+v+'</text>'
}
function bar(x,y,len,c,h=10){
  svg+='<rect x="'+x+'" y="'+y+'" width="'+len+'" height="'+h+'" fill="'+c+'" rx="2"/>'
}
function begin(h,caption,title,sub){
  svg='<svg xmlns="http://www.w3.org/2000/svg" width="1250" height="'+h+'" viewBox="0 0 1250 '+h+'"><rect width="100%" height="100%" fill="#fcfdfd"/><g font-family="Helvetica Neue,Arial,sans-serif">'
  txt(42,40,'M4    /    QWEN3.5-4B    /    '+caption,16,mojo,700)
  txt(42,90,title,34,ink,700);txt(42,125,sub,18,text)
}
function end(f){
  writeFileSync(file(f+'.svg'),svg+'</g></svg>\n')
  execFileSync('rsvg-convert',['-o',file(f+'.png'),file(f+'.svg')])
}
const arms=['mlx2','mojo2','mlx4','mojo4','mirai']
const names=['MLX-LM · 2-bit','Our Mojo · 2-bit','MLX-LM · 4-bit','Our Mojo · 4-bit','Our Mojo · Mirai']
const base=JSON.parse(readFileSync(file('../v0.01/stats.json'))).metrics
const checks=[base.mlx2.checks,s.checks[2].correct,base.mlx4.checks,s.checks[4].correct,base.ours.checks]
begin(740,'10 REUSED CHATS    /    64 TOKENS','Is the faster decode worth the wait?',
 'Warm worker medians. Each pair runs the same affine checkpoint. Mirai uses different weights and kernels.')
for(const [i,arm] of arms.entries()){
  const y=230+82*i+Math.floor(i/2)*22,c=i===4?ink:i%2?mojo:mlx
  txt(42,y,names[i],20,c,700)
  if(i===2||i===4)bar(42,y-69,1160,line,1)
  for(const [j,[key,label,unit,format]] of [
    ['rate','Decode ↑','tokens/s',t=>t.toFixed(2)],
    ['first','First token ↓','milliseconds',Math.round],
    ['ms','Full reply ↓','seconds',t=>(t/1000).toFixed(2)],
  ].entries()){
    const x=287+j*247
    if(!i){txt(x,169,label,19,ink,700);txt(x,190,unit,15,text)}
    txt(x,y,format(w[arm][key]),20,c,700)
    bar(x,y+13,190,line);bar(x,y+13,190*w[arm][key]/Math.max(...arms.map(k=>w[k][key])),c)
  }
  if(!i){txt(1050,169,'Checks',19,ink,700);txt(1050,190,'correct out of 12',15,text)}
  txt(1050,y,checks[i]+'/12',20,c,700)
}
bar(42,652,1160,line,1)
txt(42,684,'Checks use 12 separate short questions. MLX-LM and Mirai scores come from v0.01. Both 2-bit paths missed all 12.',17)
txt(42,714,'Low Power Mode on. A subset of the v0.01 prompts with shorter caps. These timings exclude HTTP and model loading.',16,text)
end('chats')

begin(658,'MATCHED MATRIX TEST','Same weights, same vector, one projection',
  'Median of six launches per setup, 15 timed calls each. Gate and down stack 32 layers. Lower is better.')
for(const [i,k] of ['gate2','down2','head2','gate4','down4','head4'].entries()){
  const a=s.projections[k],y=218+i*57+(i>=3?32:0)
  if(i===3)bar(42,y-48,1160,line,1)
  txt(42,y+6,k.at(-1)+'-bit',18,ink,600)
  txt(125,y+6,['FFN gate','FFN down','Vocabulary'][i%3],19,ink,600)
  const max=Math.max(...Object.values(s.projections).flatMap(p=>[p.mlx,p.mojo]))
  for(const [j,name] of ['mlx','mojo'].entries()){
    const c=j?mojo:mlx,x=288+j*463
    if(!i)txt(x,177,j?'Our Mojo kernel':'MLX quantized_matmul',19,c,700)
    bar(x,y-6,287,line,12);bar(x,y-6,287*a[name]/max,c,12)
    txt(x+397,y+6,a[name].toFixed(2)+' ms',19,c,700,'end')
  }
}
bar(42,566,1160,line,1)
txt(42,599,'The measured interval includes dispatch and a host wait. The two implementations use different host APIs.',17)
txt(42,630,'A projection test leaves out prompt processing, recurrent updates, attention, sampling and token delivery.',16,text)
end('kernels')
begin(510,'MOJO VS MLX-LM','Where did the extra time go?',
  'Total extra worker time across ten 64-token replies per checkpoint. Both engines ran the same files and tokenized inputs.')
for(const [i,c] of ['Time to first token','Rest of reply'].entries()){
  bar(44+315*i,166,26,i?mlx:mojo,14);txt(80+315*i,180,c,17,ink,600)
}
for(const [i,b] of [2,4].entries()){
  const a=s.pairs['mojo'+b+'_mlx'+b],y=215+i*92,scale=0.11
  const first=a.totalFirstMs,rest=a.totalGapMs-first
  txt(44,y+32,b+'-bit',20,ink,700)
  bar(139,y,first*scale,mojo,51);bar(139+first*scale,y,rest*scale,mlx,51)
  txt(139+first*scale/2,y+32,(first/1000).toFixed(2)+' s',18,'white',700,'middle')
  txt(139+(first+rest/2)*scale,y+32,(rest/1000).toFixed(2)+' s',18,'white',700,'middle')
  txt(1197,y+32,(100*first/a.totalGapMs).toFixed(1)+'% before first',18,ink,600,'end')
}
bar(43,397,1164,line,1)
txt(42,436,'The prototype repeats a matrix–vector operation for each prompt position. It has no tiled affine prompt kernel.',17,ink)
txt(42,470,'These are sums of worker clock differences, including tokenization. They do not measure GPU idle time.',17,text)
end('gap')
