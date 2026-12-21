// Synthetic shape selection only. LAB_STAGES includes the split-K reductions.
import {child,ask} from './trellis_worker.mjs'
try{
  const sizes=[16,24,32,48,64,72,96,128,160,256]
  for(let pass=0;pass<3;pass++){
    for(const n of (pass%2?[...sizes].reverse():sizes)){
      const best=[16,24,32,48,64].find(v=>v>=n)||64
      const jobs=[[best,1],[best,2],[best,4],[best,8]]
      if(n>=48)for(const w of [24,32,48,64])if(w<best&&Math.ceil(n/w)*w<=n*1.35)jobs.push([w,1])
      const order=pass===0?jobs:pass===1?jobs.reverse():jobs.slice(2).concat(jobs.slice(0,2))
      let token
      for(const [width,parts] of order){
        const r=await ask({prompt:' red'.repeat(n),limit:1,width,parts})
        if(r.prompt_tokens!==n||r.tokens[0]!== (token??=r.tokens[0]))throw Error('shape or token drift')
        console.log(JSON.stringify({n,pass,width,parts,ms:r.ms,gpu:r.gpu_ms,token}))
      }
    }
  }
}finally{child.stdin.end()}
