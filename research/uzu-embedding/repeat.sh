#!/bin/bash
# Run from the project root after the uzu-decode setup. Only writes to the scratch cache.
set -euo pipefail; z=.cache/uzu/embedding-check; mkdir -p "$z"; sed -e 's/if(!lean)table=alloc/if(!lean||getenv("LAB_EAGER_EMBED"))table=alloc/' -e '538s/if(lean)/if(!table)/' experiments/trellis.mm >"$z/check.mm"
diff -u experiments/trellis.mm "$z/check.mm"|grep '^[+-] ' || true
lib="$PWD/.cache/stock-bin"
link_worker() {
    clang++ -Iexperiments -std=c++20 -O3 -mcpu=apple-m4 -fobjc-arc -I.cache/llama-src/{vendor/nlohmann,include,ggml/include} \
        "$1" experiments/trellis_sme.S .cache/uzu/dot.o .cache/native/obj/graph.o \
        -L"$lib" -lllama -lggml -lggml-base -Wl,-rpath,"$lib" -framework Metal -framework Foundation -o "$2"
}

link_worker "$z/check.mm" "$z/check"
node --input-type=module - <<'NODE'
import {spawn,execFileSync} from 'node:child_process'
import {once} from 'node:events'
import {createInterface} from 'node:readline'
import {writeFileSync} from 'node:fs'
import assert from 'node:assert/strict'
const d='.cache/uzu/embedding-check/',m=p=>JSON.parse(execFileSync('.cache/uzu/decode/memory',[String(p)]))
let ref,stats=[]
for(let eager of [false,true,true,false]){
 const child=spawn(d+'check',[],{env:{...process.env,LAB_PACKED_PREFILL:'1',LAB_ROW_REUSE:'15',LAB_FFN:'7',...eager&&{LAB_EAGER_EMBED:'1'}}})
 const done=once(child,'exit')
 const lines=createInterface({input:child.stdout})[Symbol.asyncIterator]()
 let log=''
 child.stderr.on('data',c=>log+=c)
 try{
  const replies=[]
  for(const [user,limit] of [['Why is the sky blue?',8],['Describe a simple weekend breakfast and give the steps.',24]]){
    child.stdin.write(JSON.stringify({user,limit,batch:64})+'\n')
    const l=await lines.next()
    assert(!l.done,log)
    const r=JSON.parse(l.value)
    assert.equal(r.tokens.length,limit)
    replies.push(r.tokens)
  }
  if(ref)assert.deepEqual(replies,ref)
  ref=replies
  const rec={eager,metalGB:+log.match(/([\d.]+) GB allocated/)[1],...m(child.pid)}
  console.log(rec);stats.push(rec)
 }finally{child.stdin.end();await done}
}
const mean=(eager,k)=>stats.filter(r=>r.eager===eager).reduce((a,b)=>a+b[k],0)/2
const delta=mean(true,'footprint')-mean(false,'footprint')
console.log({delta,modelEmbeddingBytes:248320*2560*2,share:delta/(3004247148-1579765060)})
writeFileSync(d+'measured.json',JSON.stringify({stats,delta,match:true},null,2))
NODE
sed -e 's/if(!lean)table=alloc/table=alloc/' -e '538s/if(lean)/if(mapped)/' -e '/int plan=preset;/a\
    bool mapped=true;
' -e '/run.rows=req.value/i\
                run.mapped=req.value("mapped",true);
' experiments/trellis.mm >"$z/timing.mm"
diff -u experiments/trellis.mm "$z/timing.mm"|grep '^[+-] ' || true
link_worker "$z/timing.mm" "$z/timing"
LAB_TRELLIS_WORKER="$z/timing" LAB_PACKED_PREFILL=1 LAB_ROW_REUSE=15 LAB_FFN=7 node --input-type=module - <<'NODE'
import {ask,child} from './experiments/trellis_worker.mjs'
import {median,interval} from './experiments/step_stats.mjs'
import fs from 'node:fs'
import assert from 'node:assert/strict'
const src=JSON.parse(fs.readFileSync('research/uzu-decode/sources.json'))
const prompts=JSON.parse(fs.readFileSync('.cache/uzu/decode/'+src.sha256+'.json'))
const all=src.list.slice(0,30).map(r=>r.index)
const rows=[]
try{
 for(const mapped of [false,true])await ask({user:'Why is the sky blue?',limit:2,mapped})
 for(const [i,index] of all.entries()){
   const run=mapped=>ask({user:prompts[index],limit:1,batch:64,mapped})
   const a=await run(i%2===0),b=await run(i%2!==0)
   assert.deepEqual(a.tokens,b.tokens)
   assert.deepEqual(a.ids,b.ids)
   const [mapped,gpu]=i%2?[b,a]:[a,b]
   rows.push({index,mappedFirst:i%2===0,n:a.prompt_tokens,mapped:mapped.ttft_ms,gpu:gpu.ttft_ms,saved:100*(1-gpu.ttft_ms/mapped.ttft_ms)})
 }
}finally{child.stdin.end()}
const summary={n:rows.length,wins:rows.filter(r=>r.saved>0).length,median:median(rows.map(r=>r.saved)),ci95:interval(rows)}
console.log(summary)
fs.writeFileSync('.cache/uzu/embedding-check/timing.json',JSON.stringify({summary,rows},null,2))
NODE
