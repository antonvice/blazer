import fs from 'node:fs'
import {median} from './step_stats.mjs'
import assert from 'node:assert/strict'
const dir=process.argv[2]||'research/uzu-ffn'
const rows=name=>fs.readFileSync(dir+'/'+name+'.jsonl','utf8').trim().split('\n').map(JSON.parse)
const summary={}
for(let name of ['decode','tiles','shape','mixed','combined','confirm']){
 let a=rows(name),sets=Object.groupBy(a,r=>r.plan),old=sets['0']
 summary[name]={}
 for(let [k,g] of Object.entries(sets)){
 let pairs=g.map(t=>[t,old.find(r=>t.i===r.i&&t.round===r.round)])
 assert(pairs.every(([t,r])=>t.prompt_tokens===r.prompt_tokens&&t.tokens.join()===r.tokens.join()))
 let stat=(f)=>{const s=pairs.map(([t,u])=>100*(1-f(t)/f(u)));return {median:median(s),wins:s.filter(p=>p>0).length}}
 let med=f=>median(g.map(f))
 let full=t=>t.ms,prompt=t=>t.ttft_ms,decode=t=>(t.ms-t.ttft_ms)/(t.tokens.length-1)
 summary[name][k]={n:g.length,ms:med(full),firstMs:med(prompt),decodeMs:med(decode),request:stat(full),first:stat(prompt),perToken:stat(decode)}
 }
}
fs.writeFileSync(dir+'/screens.json',JSON.stringify(summary,null,2)+'\n')
