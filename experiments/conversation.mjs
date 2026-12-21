// Stream identical, already formatted chat histories to local completion APIs.
import { readFileSync, writeFileSync } from 'node:fs'
import { performance } from 'node:perf_hooks'
import { createHash } from 'node:crypto'

const [arm, file, rounds = '3', port = '18978', limit = '64'] = process.argv.slice(2)
const json = path => JSON.parse(readFileSync(path, 'utf8'))
async function post(route, body, target = port) {
  const response = await fetch('http://127.0.0.1:' + target + route, {method:'POST', headers:{'Content-Type':'application/json'},
    body:JSON.stringify(body), signal:AbortSignal.timeout(600000)})
  if (!response.ok) throw Error(response.status+' '+(await response.text()).slice(0,800))
  return response
}
if (arm === 'render') {
  const tasks = {}
  for (const [name, messages] of Object.entries(json(process.argv[7] ?? 'experiments/conversation.json'))) {
    const {prompt} = await (await post('/apply-template',{messages,chat_template_kwargs:{enable_thinking:false}})).json()
    const {tokens} = await (await post('/tokenize',{content:prompt,parse_special:true,add_special:true})).json()
    if (!prompt || !tokens?.length) throw Error('empty prompt')
    tasks[name] = {prompt,tokens}
  }
  writeFileSync(file,JSON.stringify(tasks,null,2)+'\n',{flag:'wx'})
  process.exit(0)
}
const tasks = json(file)
const names = Object.keys(tasks)
async function request(task, round, cap, engine) {
  const {prompt,tokens} = tasks[task]
  const start = performance.now()
  const byId=process.env.LAB_PROMPT_IDS==='1'
  const response = await post('/v1/completions',{model:'qwen4b',prompt:byId?tokens:prompt,temperature:0,
    max_tokens:cap,stream:true,stream_options:{include_usage:true},
    ...(milestones ? {timings_per_token:true} : {}),
    ...(engine.startsWith('max') ? {reasoning_split:false,return_token_ids:true} : {cache_prompt:false})},
    Number(port)+engines.indexOf(engine))
  let first, usage, timings, finish, promptIds, done=false, text='', rest=''
  const ids=[],checkpoints=[]
  for await (const chunk of response.body.pipeThrough(new TextDecoderStream())) {
    const lines = (rest+chunk).split('\n')
    rest = lines.pop()
    for (const line of lines) {
      if (!line.startsWith('data:')) continue
      const data = line.slice(5).trim()
      if (data === '[DONE]') { done=true; continue }
      const item = JSON.parse(data)
      if (item.error) throw Error(JSON.stringify(item.error))
      const choice = item.choices?.[0]
      if (choice?.text) {
        first ??= performance.now()
        text += choice.text
      }
      if (choice?.token_ids) ids.push(...choice.token_ids)
      if (choice?.prompt_token_ids?.length) promptIds = choice.prompt_token_ids
      usage = item.usage ?? usage
      timings = item.timings ?? timings
      // A token split across UTF-8 chunks can delay the first event at a
      // boundary. Keep the reported token count with its client timestamp.
      if(milestones && timings?.predicted_n >= (checkpoints.length+1)*128)
        checkpoints.push([timings.predicted_n,performance.now()-start])
      finish = choice?.finish_reason ?? finish
    }
  }
  const ms = performance.now()-start
  if (!done || !first || !['stop','length'].includes(finish) || !(usage?.completion_tokens > 0)
      || usage.prompt_tokens_details?.cached_tokens || timings?.cache_n || usage.completion_tokens>cap)
    throw Error(JSON.stringify({task,done,first,finish,usage,timings,text}))
  const n = usage.completion_tokens
  return {arm:engine,round,task,ms,ttft_ms:first-start,output_tokens:n,...(byId?{input:'ids'}:{}),
    decode_tps:(n-1)*1000/(ms-(first-start)),prompt_tokens:usage.prompt_tokens,
    prompt_length_match:tokens.length===usage.prompt_tokens,
    prompt_ids_match:promptIds ? JSON.stringify(promptIds)===JSON.stringify(tokens) : null,
    finish,sha256:createHash('sha256').update(text).digest('hex'),text,ids,timings,
    ...(milestones?{checkpoints}:{})}
}
const engines = arm === 'paired-q4' ? ['stock-q4','native-q4'] :
  arm === 'crossover' ? process.argv[7].split(',') : [arm]
const sustained = arm==='crossover' && process.argv[8]==='sustained'
const fourWay = arm==='crossover' && process.argv[8]==='verify30'
const multilingual=arm==='crossover' && process.argv[8]==='polyglot'
if(multilingual && (engines.length!==4 || names.length!==32 || Number(rounds)!==1))
  throw Error('polyglot expects 32 prompts and four engines')
if(fourWay && (names.length!==30 || engines.length!==4 || Number(rounds)!==1))
  throw Error('verify30 requires 30 tasks and four engines in a single pass')
const milestones = sustained && process.env.MILESTONES==='1'
if(sustained && (names.length!==3 || engines.length!==3 || Number(rounds)!==3))
  throw Error('The sustained comparison requires three prompts, engines and rounds')
const warm=[]
const warmName=process.env.LAB_WARM_INPUT?'__warm__':names[0]
if(process.env.LAB_WARM_INPUT)tasks[warmName]=Object.values(json(process.env.LAB_WARM_INPUT))[0]
for (const engine of engines) warm.push(await request(warmName,0,8,engine))
if(process.env.LAB_WARM)writeFileSync(process.env.LAB_WARM,JSON.stringify(warm,null,2)+'\n',{flag:'wx'})
for (let r=0; r<Number(rounds); r++) {
  for (let i=0;i<names.length;i++) {
    const task = names[(r+i)%names.length]
    // For two servers each task sees both orders. Larger screens rotate
    // positions, then reverse the cycle so no arm always follows another.
    const j = names.indexOf(task)
    // Orthogonal rotations give each engine all three order positions at
    // every length as well as on every prompt.
    const rotating = fourWay ? engines.slice(0,3) : engines
    const k = (j+(sustained?2:1)*r)%rotating.length
    const cycle = rotating.slice(k).concat(rotating.slice(0,k))
    const reverse = sustained ? process.env.REVERSE_ORDER==='1' :
      engines.length>2 && (j+Math.floor(r/engines.length))%2
    let order = reverse ? cycle.reverse() : cycle
    if(arm==='crossover' && process.argv[8]==='mirror'){
      const offset=j%engines.length
      order=engines.slice(offset).concat(engines.slice(0,offset))
      if(r%2)order.reverse()
    }
    if(multilingual){
      // Each task type gets four complete rotations and their reversals.
      const kind=task.split('_')[1]
      const index=names.slice(0,j).filter(n=>n.endsWith('_'+kind)).length
      const offset=index%4
      order=engines.slice(offset).concat(engines.slice(0,offset))
      if(Math.floor(index/4)%2)order.reverse()
    }
    if(fourWay){
      // Insert stock MTP in every slot of each three-engine permutation.
      // The last six orders balance every pair at 15 AB and 15 BA.
      const pos=j<24 ? (j%6+Math.floor(j/6))%4 : [2,3,2,1,1,0][j-24]
      order.splice(pos,0,engines[3])
    }
    const cap=sustained?[128,256,512][(j+r)%3]:Number(limit)
    for (const engine of order) {
      const row=await request(task,r+1,cap,engine)
      if(sustained)row.budget=cap
      console.log(JSON.stringify(row))
    }
  }
}
