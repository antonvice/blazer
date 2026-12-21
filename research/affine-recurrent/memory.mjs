import {execFileSync} from 'node:child_process'
import {setTimeout as sleep} from 'node:timers/promises'

export const pressure=()=>+execFileSync('sysctl',['-n','kern.memorystatus_vm_pressure_level'])
export async function waitForMemory(small){
  for(;;){
    const level=pressure()
    if(level===1)return
    if(small&&level===2){
      const free=String(execFileSync('memory_pressure',['-Q'])).match(/free percentage: (\d+)%/)
      if(free&&+free[1]>=25)return
    }
    await sleep(5000)
  }
}
