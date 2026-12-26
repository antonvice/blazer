// Matched, complete trials only. Bootstrap whole prompts, including both engine orders.
import assert from 'node:assert/strict'
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
const panel = JSON.parse(readFileSync(new URL('chats.json',import.meta.url)))
const paths = process.argv.slice(2)
assert([2,4].includes(paths.length),'Pass candidate reference [candidate-repeat reference-repeat] run directories')
const trials = paths.map(path => {
  const rows = readFileSync(path+'/requests.jsonl','utf8').trim().split('\n').map(JSON.parse)
  assert.equal(rows.length,panel.length,'Incomplete trial')
  rows.forEach(({label,cap,inputHash,ms,input,output,peakBytes},i)=>{
    const [name,limit,content] = panel[i]
    assert(label===name && cap===limit && inputHash===createHash('sha256').update(content).digest('hex'))
    assert(ms>0 && input>0 && output>0 && output<=cap && peakBytes>0)
  })
  return rows
})
const mean = arr => arr.reduce((a,b)=>a+b,0)/arr.length
const savings = logs => 100*(1-Math.exp(mean(logs)))
const pairs = []
for(let i=0;i<trials.length;i+=2) {
  const a=trials[i], b=trials[i+1]
  assert(a.every((x,j)=>x.input===b[j].input),'Prompt token counts differ')
  const logs = a.map((x,j)=>Math.log(x.ms/b[j].ms))
  pairs.push(logs)
  console.log({order:1+i/2, wins:logs.filter(x=>x<0).length,
    matchedText:a.filter((x,j)=>x.outputHash===b[j].outputHash).length,
    savedPercent:savings(logs), candidateOutput:mean(a.map(x=>x.output)),referenceOutput:mean(b.map(x=>x.output))})
}
const logs = panel.map((_,j)=>mean(pairs.map(p=>p[j])))
let seed=42
const draw=()=>logs[Math.floor(((seed=(Math.imul(seed,1664525)+1013904223)>>>0)/4294967296)*logs.length)]
const samples=Array.from({length:10000},()=>savings(logs.map(draw))).sort((a,b)=>a-b)
console.log({prompts:logs.length, pairedSavingsPercent:savings(logs), interval95:[samples[250],samples[9749]]})
console.log('Check answer quality, settings, pressure, swap and peak memory before claiming a win.')
