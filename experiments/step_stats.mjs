// Two-order trials. Keep both measurements of each chat together when resampling.
export const sum=(a,f)=>a.reduce((s,r)=>s+f(r),0)
export function median(a){
  if(!a.length)return null
  const x=a.toSorted((a,b)=>a-b)
  return (x[(x.length-1)>>1]+x[x.length>>1])/2
}
export function interval(byChat){
  let seed=237103
  const samples=Array.from({length:10000},()=>median(byChat.map(()=>{
    seed=(Math.imul(1664525,seed)+1013904223)>>>0
    return byChat[Math.floor(seed/4294967296*byChat.length)].saved
  }))).sort((a,b)=>a-b)
  return [samples[249],samples[9749]]
}
