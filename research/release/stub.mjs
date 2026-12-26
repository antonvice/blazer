import http from 'node:http'
const stream = x=>'data: '+JSON.stringify(x)+'\n\n'
http.createServer((req,res)=>{
 if(req.url==='/health')return res.end('ok')
 req.resume()
 res.setHeader('Content-Type','text/event-stream')
 res.write(stream({choices:[{delta:{content:'one'}}]}))
 setTimeout(()=>res.end(stream({choices:[{delta:{content:'two'}}],usage:{prompt_tokens:6,completion_tokens:2}})+'data: [DONE]\n\n'),55)
}).listen(Number(process.argv.at(-1)),'127.0.0.1')
