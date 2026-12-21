import {spawn} from 'node:child_process'
import {createInterface} from 'node:readline'
import assert from 'node:assert/strict'
export function worker(bin,env){
  const child=spawn(bin,[],{env,stdio:['pipe','pipe','inherit']})
  const reader=createInterface({input:child.stdout})[Symbol.asyncIterator]()
  async function ask(body){
    child.stdin.write(JSON.stringify(body)+'\n')
    const {value,done}=await reader.next()
    assert(!done,'worker exited')
    const r=JSON.parse(value)
    assert(!r.error,r.error)
    return r
  }
  return {child,ask}
}
export const {child,ask}=worker(process.env.LAB_TRELLIS_WORKER||'.cache/uzu/qwen-s',process.env)
