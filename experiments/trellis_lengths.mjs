// Synthetic control. Use the unchanged isolated runner twice per length in each order.
import {readFileSync,writeFileSync,mkdirSync} from 'node:fs'
import {createHash} from 'node:crypto'
const dir=process.argv[2]||'research/uzu-packed'
const lengths=[16,17,24,32,33,48,64,65,80,96,128,192,256]
const list=[],prompts={}
for(const block of [0,1]){
  const order=['prior','lab','uzu']
  if(block)order.reverse()
  for(const length of block?lengths.toReversed():lengths){
    const index=list.length
    prompts[index]='Repeat'+' foo'.repeat(length-13)
    list.push({index,block,order,length,cap:1})
  }
}
const data=JSON.stringify(prompts),sha256=createHash('sha256').update(data).digest('hex')
writeFileSync('.cache/uzu/packed/'+sha256+'.json',data)
mkdirSync(dir+'/lengths')
writeFileSync(dir+'/lengths/config.json',readFileSync(dir+'/config.json'))
writeFileSync(dir+'/lengths/sources.json',JSON.stringify({sha256,list},null,2)+'\n')
