const fs=require('fs')
for(let [arm,path] of [['mirai','.cache/uzu/split'],['mlx2','.cache/bench001/mlx2'],['mlx4','.cache/bench001/mlx4']]){
let f=fs.openSync(path+'/model.safetensors','r'),b=Buffer.alloc(3000000);fs.readSync(f,b)
let h=JSON.parse(b.subarray(8,8+b.readUInt32LE())),sum={}
for(let [k,t] of Object.entries(h)){
 if(k==='__metadata__')continue
 if(arm==='mirai'?!/incoherence_signs|quantized/.test(k):!h[k.replace(/[^.]+$/,'scales')])continue
 let part=/embed/.test(k)?'head':/mlp/.test(k)?'ffn':'rest'
 let n=t.data_offsets[1]-t.data_offsets[0]
 sum[part]=(sum[part]||0)+n
}
console.log(arm,sum,Object.values(sum).reduce((x,y)=>x+y))
}
