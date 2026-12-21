// Fixed, disjoint questions. Each of the six engine orders appears twice, once with three and once with two questions.
import {readFileSync,writeFileSync} from 'node:fs'
import {createHash} from 'node:crypto'
import assert from 'node:assert/strict'
const read=f=>readFileSync(f,'utf8'),sha=s=>createHash('sha256').update(s).digest('hex')
const decode=process.argv.includes('decode'),ffn=process.argv.includes('ffn')||decode
const suite=decode?'decode':ffn?'ffn':'packed'
const used=['solo/sources','fuse/sources','step/fresh-sources','uzu-long/sources','uzu-long/final/sources','uzu-force/sources']
  .map(f=>read('research/'+f+'.json')).join('')+(ffn?read('research/uzu-packed/sources.json'):'')
const sets=decode?[
  [339,295,1972,1768,508,1557,1425,24,904,1780],
  [131,1185,463,527,644,201,1691,929,1257,805],
  [37,1792,1805,391,1069,1984,379,1341,443,1907]
]:ffn?[
  [415,1793,945,627,529,2053,1435,350,153,1918],
  [49,210,1565,910,610,729,175,133,606,247],
  [676,517,218,631,688,774,2091,235,941,709]
]:[
  [1385,874,501,1228,1583,1079,1185,1939,2151,1071],
  [1035,1088,1447,1154,964,1345,399,379,419,435],
  [1097,1176,1252,2127,0,2131,89,427,567,1534]
]
const reserves=decode?[1821,941,1740,1144,1537,1007,577,1642,1233,261,539,1095,1081,1708,1309,1800]:ffn?[265,615,1689,589,463,1370,1189,32,374,725,931,513,366,1621,2196,1423,1321,1990,976,1203]:[1968,455,758,1261,1701,459,1044,354,898,849]
const history=used+(decode?read('research/uzu-ffn/sources.json'):'')
const inputs=decode?'.cache/uzu/decode/inputs/':'.cache/solo/'
const prompts={},seen=new Set()
const orders=['lpu','pul','ulp','upl','plu','lup']
const list=[...Array.from({length:30},(_,i)=>sets[i%3][Math.floor(i/3)]),...reserves].map((index,i)=>{
  const {row}=JSON.parse(read(inputs+Math.floor(index/100)*100+'.json')).rows.find(r=>r.row_idx===index)
  const text=row.text.trim(),hash=sha(text)
  assert(row.review_result&&!row.deleted&&!row.synthetic&&!row.parent_id&&row.role==='prompter')
  assert(!history.includes(row.message_id)&&!history.includes(hash)&&!seen.has(hash)&&!text.includes('<|'))
  seen.add(hash)
  prompts[index]=text
  const spare=i>=30,cap=spare?128:128<<(i%3)
  const block=i<18?Math.floor(i/3):i<30?6+Math.floor((i-18)/2):12+i-30
  const order=Array.from(orders[block%6],k=>({l:'lab',p:'prior',u:'uzu'})[k])
  return {index,cap,spare,block,order,id:row.message_id,lang:row.lang,hash}
})
const data=JSON.stringify(prompts)
const manifest={dataset:'https://huggingface.co/datasets/OpenAssistant/oasst1',split:decode?'train':'validation',sha256:sha(data),list}
const file='research/uzu-'+suite+'/sources.json'
if(process.argv[2]==='freeze')writeFileSync(file,JSON.stringify(manifest,null,2)+'\n',{flag:'wx'})
else assert.deepEqual(JSON.parse(read(file)),manifest)
writeFileSync('.cache/uzu/'+suite+'/'+manifest.sha256+'.json',data)
