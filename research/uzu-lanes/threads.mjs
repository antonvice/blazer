// Extend the two conversations that missed in the earlier test, plus two new scripts.
import {readFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import {child,ask} from '../../experiments/trellis_worker.mjs'
const chats=JSON.parse(readFileSync('.cache/uzu/chats.json'))
const threads={
  travel:['¿Y en tren cuánto tardaría?','¿Y el precio?','¿Hay tren nocturno?','¿Qué puedo ver en el camino?','¿Qué ruta elegirías y por qué?'],
  chaos:['Приведи простой пример.','А более сложный?','Как это проверить?','Что я должен запомнить?','Какой учебник почитать?'],
  python:['How would you teach a novice to store the dates, euros and notes for expenses in a Python program? I would like to start with the smallest program I can run directly on a Mac.','What should I name the file?','How do I read the rows back?','How about the total?','How do I handle a missing value?','Add a test for that.'],
  garden:['I have a tiny balcony and want to grow herbs. What should I plant?','It faces east.','I only have two pots.','What about mint?','How often should I water it?','Will it survive the winter?']
}
const turn=(role,content)=>'<|im_start|>'+role+'\n'+content+'<|im_end|>\n'
const assistant='<|im_start|>assistant\n<think>\n\n</think>\n\n'
const sha=obj=>createHash('sha256').update(JSON.stringify(obj)).digest('hex')
const [arm,pass]=process.argv.slice(2)
try{
  await ask({user:'Hello',limit:4})
  const keys=Object.keys(threads)
  for(const key of (+pass?keys.reverse():keys)){
    const qs=threads[key].slice()
    let prompt=(chats[key]?.map(r=>turn(r.role,r.content)).join('')??turn('user',qs.shift()))+assistant
    for(let i=0;i<6;i++){
      const r=await ask({prompt,session:key,limit:8,audit:true})
      console.log(JSON.stringify({key,arm,pass:+pass,i,n:r.prompt_tokens,cached:r.cached_tokens,ms:r.ms,ttft:r.ttft_ms,ids:sha(r.ids),state:sha(r.audit),tokens:r.tokens}))
      if(qs.length)prompt+=r.text+'<|im_end|>\n'+turn('user',qs.shift())+assistant
    }
  }
}finally{child.stdin.end()}
