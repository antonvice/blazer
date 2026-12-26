// Reuse the real documentation excerpts from affine-long. Count with Qwen4 on the server.
import {readFileSync,writeFileSync} from 'node:fs'
const cases=[512,4096,8192,16384,32768].map(n=>['Docs '+n,48,readFileSync('.cache/affine-long/'+n+'.txt','utf8')])
writeFileSync('.cache/q4ctx/docs.json',JSON.stringify(cases))
