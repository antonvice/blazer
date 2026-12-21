// A local smoke test, independent of the model-specific benchmark. One process at a time.
import {pressure,waitForMemory} from './memory.mjs'
import assert from 'node:assert/strict'
import {execFileSync,spawnSync} from 'node:child_process'
import {appendFileSync,closeSync,existsSync,mkdirSync,openSync,unlinkSync} from 'node:fs'
import {basename} from 'node:path'
const [file,...models]=process.argv.slice(2)
assert(file,'node models.mjs OUTPUT.jsonl [MODEL ...]')
if(!models.length)models.push(
  '.cache/models/SmolLM2-135M-Instruct-Q4_K_M.gguf',
  ...['UD-IQ2_M','Q4_K_M','Q8_0'].map(q=>'.cache/models/Qwen3.5-0.8B-'+q+'.gguf'),
  '.cache/models/mlx-4bit','mlx2','mlx4','.cache/bench001/mlx4','.cache/bench001/mlx2',
  '.cache/models/Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf')
mkdirSync('.cache/affine-long',{recursive:true})
const lock='.cache/affine-long/running'
const cmd=process.env.QWEN_CLI?[process.env.QWEN_CLI,process.cwd()]:['./qwen']
const prompt='What is six times seven? Reply with the digits only.'
closeSync(openSync(lock,'wx'))
try{
  for(const model of models){
    const gguf=model.endsWith('.gguf')
    if(!['mlx2','mlx4'].includes(model))assert(existsSync(model),model)
    const glimmer=model.includes('Glimmer')
    const args=['run','--model',model,'--tokens',glimmer?'256':'12',prompt]
    if(gguf)args.push('--context',glimmer?'1024':'512')
    await waitForMemory(model==='.cache/models/mlx-4bit')
    if(glimmer){
      // Avoid duplicating an already running instance.
      const open=spawnSync('lsof',['-Fn',model],{encoding:'utf8'})
      assert(open.status===1&&!open.stdout,'Glimmer is already loaded or cannot be checked')
    }
    const explain=execFileSync(cmd[0],[...cmd.slice(1),...args,'--explain'],{encoding:'utf8'})
    const backend=explain.split(' via ')[1].trim().split(' context ')[0].replace(process.cwd()+'/.cache/','')
    const begin=Date.now()
    const r=spawnSync('/usr/bin/time',['-l',...cmd,...args],{encoding:'utf8'})
    const end=Date.now()
    if(r.status!==0)throw Error(model+' '+(r.error??r.stderr.slice(-500)))
    const output=r.stdout.trim()
    assert(output.length,model+' produced no text')
    const text=gguf&&output.includes('[Start thinking]')?
      (output.split('[End thinking]')[1]??'').trim():output.split(prompt).at(-1).trim()
    const row={model,backend,begin,end,pressure:pressure(),peak:+r.stderr.match(/(\d+)\s+peak memory footprint/)[1],
       ...(glimmer?{device:'metal',limit:256,context:1024,stoppedBeforeAnswer:!text}:{}),
       answer:text.slice(0,200),matched:/\b42\b/.test(text)}
    appendFileSync(file,JSON.stringify(row)+'\n')
    console.log(basename(model),row.matched,row.answer.slice(0,80))
  }
}finally{unlinkSync(lock)}
