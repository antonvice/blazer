// Reuse the pinned Metal backend, its fusion checks and the previous Q5_K tile.
import {execFileSync as run} from 'node:child_process'
import {writeFileSync,symlinkSync,readdirSync} from 'node:fs'
import {root,out,read,replace,build} from './m4_build.mjs'
const mojo=process.env.MOJO_GPU||'.cache/max/bin/mojo'
if(!run(mojo,['--version'],{encoding:'utf8'}).includes('1.2.0 (2016d0cd)'))throw Error('Check AIR ABI')
const pair='g: Bytes, u: Bytes, x: Floats, y: Out', mat='w: Bytes, x: Floats, r: Floats, y: Out'
const norm='x: Floats, w: Floats, z: Floats, y: Out, eps: Float32'
const kernels=[
  ...[1,4].map(n=>['heads'+n,norm,'gated[False](x,w,z,y,eps)']),
  ...[8,16].map(n=>['lanes'+n,pair,'tandem['+n+'](g,u,x,y)']),
  ...[1,2].map(n=>['outp'+n,mat,'matvec[5,16,'+n+',32,True](w,x,r,y)']),
  ...[1,2].map(n=>['qkv'+n,mat,'matvec[5,10,'+n+',16,False](w,x,r,y)']),
  ['shared16',pair,'stream[8,2,True,True](g,u,x,y)'],
  ['shared32',pair,'stream[4,2,True,False](g,u,x,y)'],
  ['headsAir',norm,'gated[True](x,w,z,y,eps)'],
  ['sharedAir',pair,'air_stream[4,2,True,False](g,u,x,y)'],
]
// Replace the full-warp reduction while keeping the tile and operands identical.
const stream=read('experiments/solo_air.mojo')
writeFileSync(out+'/native_sum.mojo','from std.ffi import external_call\n'+stream.slice(stream.indexOf('from max.gpu'))
  .replaceAll('warp.sum(', 'external_call["air.simd_sum.f32", Float32]('))
writeFileSync(out+'/ops.mojo',`from max.gpu.host import DeviceContext
from step_air import Bytes, Floats, Out, matvec
from solo_air import stream
from native_sum import stream as air_stream
from fuse_air import gated, tandem

`+kernels.map(([name,args,body])=>'def '+name+'('+args+'):\n    '+body+'\n').join('\n')+
  '\ndef main() raises:\n    var ctx = DeviceContext()\n'+
  kernels.map(([name])=>'    _ = ctx.compile_function['+name+']()\n').join(''))
run(mojo,['build','-I','experiments','--target-accelerator=apple-m4','--emit','air','-O3',
  out+'/ops.mojo','-o',out+'/bench.bc'],{stdio:'inherit'})
const paths=kernels.map(([name])=>{
  const files=readdirSync(out).filter(f=>f.endsWith('.air')&&f.startsWith('bench_ops_'+name+'_'))
  if(files.length!==1)throw Error('Missing AIR function '+name)
  const lib=out+'/'+name+'.metallib'
  run('xcrun',['metallib',out+'/'+files[0],'-o',lib],{stdio:'inherit'})
  return '@'+JSON.stringify(lib)
})
const dir='ggml/src/ggml-metal',header='ggml-metal-fusion.h',end='} ggml_metal_fusion_id;'
writeFileSync(out+'/'+header,replace(read(root+'/llama-src/'+dir+'/'+header),end,
  '    GGML_METAL_FUSION_STEP_ADD, GGML_METAL_FUSION_STEP_PAIR, GGML_METAL_FUSION_GATED_RMS,\n'+end)+'\n#define LAB_AIR_TOKENS 1\n')
const selector=read('experiments/step_select.inc')+`
static int fuse_norm_slot(){return step_choice(5)==10 ? 10 : step_choice(0);}
static int fuse_ffn_slot(){
    if(step_choice(6)==12)return 11;
    return step_choice(1)>=0 ? step_choice(1) : step_choice(4);
}`
const bind=`
bool lab_step_bind(ggml_metal_encoder_t,const struct ggml_metal_buffer_id *,int,int,int);
bool lab_step_bind(ggml_metal_encoder_t enc,const struct ggml_metal_buffer_id *buf,int n,int outputs,int slot) {
    static NSString *const paths[]={${paths.join(', ')}};
    if(slot<0 || slot>=${paths.length})return false;
    for(int i=0;i<n;i++)if(!buf[i].metal || buf[i].offs%4)return false;
    return lab_bind_air_outputs(enc,buf,n,outputs,paths[slot],slot);
}`
const pairCheck=replace(read('experiments/inline_check.inc'),'    const auto *a =',
  '    if (fuse_ffn_slot()<0 || !strncmp(nodes[0]->src[0]->name,"blk.32.",7)) return false;\n    const auto *a =')
const table='static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {'
function dispatch(s){
  const prefix=read('experiments/step_dispatch.inc').split('static bool step_pair(')[0]
  const mul='int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {'
  const norm='int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {'
  const call='\n    if (int used=fuse_try(ctx,idx))return used;'
  return replace(replace(s,mul,[selector,prefix,read('experiments/fuse_dispatch.inc'),mul+call].join('\n')),norm,norm+call)
}
build(dir,'ggml-metal',[
  ['ggml-metal-fusion.cpp','ggml-metal',s=>replace(s,table,[selector,pairCheck,read('experiments/fuse_check.inc'),table].join('\n')+`
    { GGML_METAL_FUSION_GATED_RMS, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL }, {}, true, fuse_norm },
    { GGML_METAL_FUSION_STEP_ADD, ops_mul_mat_add, {}, false, fuse_add },
    { GGML_METAL_FUSION_STEP_PAIR, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {}, true, lab_verify_pair },`)],
  ['ggml-metal-device.m','ggml-metal',s=>s+'\n'+read('experiments/inline_device.inc')+bind],
  ['ggml-metal-ops.cpp','ggml-metal',dispatch],
],'libggml-metal.1.2.0.dylib')
for(const suffix of ['', '.1'])symlinkSync('libggml-metal.1.2.0.dylib',out+'/libggml-metal'+suffix+'.dylib')
