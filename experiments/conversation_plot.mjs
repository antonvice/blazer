// node experiments/conversation_plot.mjs RESULTS > RESULTS/conversation.svg
import {readFileSync} from 'node:fs'
const dir = process.argv[2]
const summary = JSON.parse(readFileSync(dir + '/summary.json', 'utf8'))
const rows = readFileSync(dir + '/requests.jsonl','utf8').trim().split('\n').map(s=>JSON.parse(s))
const ink = '#172e46', muted = '#486279', teal = '#007a70', orange = '#ac5220', purple = '#6252ae'
const chart = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="760" viewBox="0 0 1100 760">',
  '<rect width="1100" height="760" fill="#fff"/><g font-family="Helvetica Neue, Arial, sans-serif">']
function label(x,y,str,size=16,color=ink,weight=400,anchor='start'){
  chart.push(`<text x="${x}" y="${y}" fill="${color}" font-size="${size}" font-weight="${weight}" text-anchor="${anchor}">${str}</text>`)
}
function line(x,y,x2,y2,color='#dce4eb',width=1){
  chart.push(`<path d="M${x} ${y} L${x2} ${y2}" stroke="${color}" stroke-width="${width}" stroke-linecap="round"/>`)
}
label(40,48,'Qwen3.5-4B  /  Everyday conversation on Apple M4',30,ink,700)
label(40,80,'Four prompts · 64-token cap · One request at a time · Warm servers · Prompt reuse off',18,muted)
const groups = [
  [123,'Q4_K_M  /  Local GGUF',[
    ['stock-q4','Stock llama.cpp',ink],['native-q4','Our native server',teal],
    ['mtp1-small-q4','Ours + Q4 head ×1',orange],['mtp2-small-q4','Ours + Q4 head ×2',orange],
    ['mtp1-q4','Ours + BF16 head ×1',orange]]],
  [455,'BF16  /  Same source weights',[
    ['stock-bf16','Stock llama.cpp',ink],['native-bf16','Our native server',teal],
    ['max-bf16','Modular MAX',purple]]]
]
const max = Math.ceil(Math.max(...rows.map(r=>r.decode_tps))/2)*2
const x = t => 275 + 393*t/max
for (const [top,heading,arms] of groups) {
  label(40,top,heading,18,ink,700)
  for (const [pos,title] of [[722,'tok/s ↑'],[841,'First text ↓'],[960,'Total ↓'],[1048,'Runs']]) {
    label(pos,top,title,15,muted,600,'end')
  }
  line(40,top+15,1055,top+15)
  for (let i=0;i<=5;i++){
    const tick=i*max/5
    line(x(tick),top+22,x(tick),top+arms.length*49+23)
    label(x(tick),top+arms.length*49+42,Number(tick.toFixed(1)),14,muted,400,'middle')
  }
  arms.forEach(([arm,name,color],i)=>{
    const stats=summary[arm], y=top+47+i*49
    const samples=rows.filter(r=>r.arm===arm)
    if(!stats || stats.n!==samples.length) throw Error('Missing measurements for '+arm)
    label(40,y+6,name,18,color,600)
    line(x(0),y,x(stats.decode_tps),y,color,5)
    samples.forEach((r,k)=>chart.push(`<circle cx="${x(r.decode_tps)}" cy="${y+((k%4)-1.5)*6}" r="4" fill="#fff" stroke="${color}" stroke-width="1.7"/>`))
    line(x(stats.decode_tps),y-13,x(stats.decode_tps),y+13,color,3)
    label(722,y+6,stats.decode_tps.toFixed(2),18,color,700,'end')
    label(841,y+6,(stats.first_text_ms/1000).toFixed(2)+' s',17,ink,400,'end')
    label(960,y+6,(stats.total_ms/1000).toFixed(2)+' s',17,ink,400,'end')
    label(1048,y+6,stats.n,17,muted,400,'end')
  })
}
line(40,677,1055,677)
label(40,705,'Lines show median streamed tokens/s. Circles show individual requests. Times are client medians.',16,muted)
label(40,732,'Sequential runs on a busy Mac. MAX rejected Q4_K. The experimental Mojo GPU kernel ran separately.',16,muted)
console.log(chart.join('\n')+'\n</g></svg>')
