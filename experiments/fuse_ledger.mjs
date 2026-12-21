// One row per trial, including failed screens. A repeat never substitutes for a chat.
import fs from 'node:fs'
import {createHash} from 'node:crypto'
const [b,out]=process.argv.slice(2),load=f=>JSON.parse(fs.readFileSync(out+'/'+f+'.json'))
const hash=createHash('sha256')
for(const f of ['libggml-metal.dylib',...fs.readdirSync(b+'/air').filter(x=>x.endsWith('.metallib')).sort()])
  hash.update(fs.readFileSync(b+'/air/'+f))
const build=hash.digest('hex')
const {winner,passed,diagnostic}=load('choice'),repeat=load('confirm').results
const comparisons=load('q4').comparisons.map(c=>c.summary),halt=load('halt')
const keep=!diagnostic&&comparisons[0].goal&&comparisons.every(c=>c.saved>0&&c.exact===24)&&halt.exact&&halt.steps>0
const rows=[['build_sha256','selection','trial','metric','screen_pct','screen_wins','repeat_pct','repeat_wins','status']]
rows.push([build,'0002000','prior Q5_K','baseline',0,'',0,'','reference'])
for(const f of ['recurrent','ffn'])for(const a of load(f).results){
  const r=repeat.find(r=>r.code===a.code)
  rows.push([build,a.code,a.trial,a.metric,a.saved.toFixed(3),a.wins,r?.saved.toFixed(3),r?.wins,
    passed.includes(a.code)?'advance':'discard'])
}
for(const [mode,{stat}] of Object.entries(load('repeat')))
  rows.push([build,winner,'combination vs prior',mode==='time'?'whole decode':'output + residual',
    '','',stat.saved.toFixed(3),stat.wins,'diagnostic'])
for(const c of comparisons)rows.push([build,winner,'candidate vs '+c.control,'request time','','',c.saved.toFixed(3),
  c.wins,keep?'keep':'discard'])
fs.writeFileSync(out+'/results.tsv',rows.map(r=>r.join('\t')).join('\n')+'\n')
console.log({build,winner,keep})
