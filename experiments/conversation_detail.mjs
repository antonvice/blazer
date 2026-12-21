// node experiments/conversation_detail.mjs RESULTS > RESULTS/detail.svg
import {readFileSync} from 'node:fs'
const read = f => readFileSync(process.argv[2]+'/'+f, 'utf8').trim()
const report = JSON.parse(read('pairs.json'))
const rounds = read('gpu/timings.jsonl').split('\n').map(JSON.parse)
const ink='#172e46', muted='#486279', teal='#007a70', orange='#ac5220'
const svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="577"><rect width="100%" height="100%" fill="white"/><g font-family="Helvetica Neue, Arial, sans-serif">']
function text(x,y,s,size=17,c=ink,w=400,a='start'){
  svg.push(`<text x="${x}" y="${y}" fill="${c}" font-size="${size}" font-weight="${w}" text-anchor="${a}">${s}</text>`)
}
function line(x,y,x2,y2,c='#dce4eb',w=1){
  svg.push(`<path d="M${x} ${y} L${x2} ${y2}" stroke="${c}" stroke-width="${w}" stroke-linecap="round"/>`)
}
text(40,47,'M4  /  Paired elapsed time versus stock llama.cpp',29,ink,700)
text(40,78,'Each dot is one comparison. Negative values mean less time. Zero is stock.',17,muted)
const raw = ['dinner','followup','explain','writing'].map(t=>report.pairs.filter(p=>p.task===t).map(p=>p.time_pct))
const data = [...raw,...['mojo_vs_stock','two_vs_stock','cached_vs_stock'].map(k=>rounds.map(r=>100*(r[k]-1)))]
const left = Math.min(-10,10*Math.floor(Math.min(...data.flat())/10))
const right = Math.max(10,10*Math.ceil(Math.max(...data.flat())/10))
const x = p=>310+(p-left)/(right-left)*610
for(let t=left;t<=right;t+=10) {
  line(x(t),141,x(t),301,t?'#dce4eb':ink,t?1:2)
  line(x(t),367,x(t),484,t?'#dce4eb':ink,t?1:2)
  text(x(t),509,(t>0?'+':'')+t+'%',14,muted,400,'middle')
}
text(40,122,'Full Q4_K_M requests  /  Two rounds with the order reversed',19,ink,700)
text(1032,122,'Median',15,muted,600,'end')
text(40,350,'Isolated Q4_K feed-forward operation  /  Six launches per variant',19,ink,700)
const names=['Dinner','Rainy-day follow-up','Database index','Story opening','Mojo · one row','Mojo · two rows','Mojo · compiled handle']
data.forEach((values,i)=>{
  const y=i<4 ? 162+i*40 : 386+(i-4)*39
  const sorted=[...values].sort((a,b)=>a-b)
  const m=(sorted[sorted.length/2]+sorted[sorted.length/2-1])/2
  text(40,y+6,names[i],18)
  line(x(sorted[0]),y,x(sorted.at(-1)),y,'#a9b9c7',2)
  for(const [j,v] of values.entries()) {
    const color=v<0 ? teal : orange
    svg.push(`<circle cx="${x(v)}" cy="${y+(j%2?4:-4)}" r="5" fill="${color}" stroke="white" stroke-width="1.2"/>`)
  }
  text(1032,y+6,(m>0?'+':'')+m.toFixed(1)+'%',18,m<0?teal:orange,700,'end')
})
text(40,553,'The native server used ggml Metal throughout. The experimental Mojo kernel was timed separately.',17,muted)
console.log(svg.join('\n')+'\n</g></svg>')
