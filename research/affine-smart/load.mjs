// Sample only system totals, never app identities.
import os from 'node:os'
function sample(){
  console.log(JSON.stringify({time:Date.now(),load1:+os.loadavg()[0].toFixed(2),free_mb:Math.round(os.freemem()/1e6)}))
}
sample()
setInterval(sample,15000)
