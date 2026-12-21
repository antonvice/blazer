import {execFileSync} from 'node:child_process'
import {writeFileSync,symlinkSync,readdirSync} from 'node:fs'
import {root,out,read,replace,build} from './m4_build.mjs'
const mojo=process.env.MOJO_GPU||'.cache/max/bin/mojo'
if(!execFileSync(mojo,['--version'],{encoding:'utf8'}).startsWith('Mojo 1.2.0 (2016d0cd)'))
  throw Error('Recheck AIR device pointer ABI')
// Order matches step_op and step_choice. All exports use a separate pipeline.
const kernels=[]
for(const [name,bits,blocks,add] of [['downq',4,36,true],['downs',6,36,true],['outp',5,16,true],
  ['qkv',5,10,false],['gate',4,10,false]])for(const tile of [1,2])
  kernels.push([name+tile,'w: Bytes, x: Floats, res: Floats, y: Out',
    'matvec['+[bits,blocks,tile,blocks===10?16:32,add?'True':'False'].join(', ')+'](w, x, res, y)'])
for(const rows of [1,4])kernels.push(['state'+rows,
  'q: Read, k: Read, v: Read, g: Read, b: Read, s: Read, pk: Read, pv: Read, pgb: Read, pend: Count, y: Write, dst: Write, cap: Int32',
  'delta['+rows+'](q, k, v, g, b, s, pk, pv, pgb, pend, y, dst, 1, 4096, cap)'])
kernels.push(['both','g: Bytes, u: Bytes, x: Floats, y: Out','stream[8, 1, True, True](g, u, x, y)'])
writeFileSync(out+'/ops.mojo',`from max.gpu.host import DeviceContext
from step_air import Bytes, Floats, Out, matvec
from prompt_air import Read, Write, Count, delta
from solo_air import stream

`+kernels.map(([name,args,body])=>'def '+name+'('+args+'):\n    '+body+'\n').join('\n')+`
def main() raises:
    var ctx = DeviceContext()
`+kernels.map(([name])=>'    _ = ctx.compile_function['+name+']()\n').join(''))
execFileSync(mojo,['build','-I','experiments','--target-accelerator=apple-m4','--emit','air','-O3',
  out+'/ops.mojo','-o',out+'/bench.bc'],{stdio:'inherit'})
const paths=kernels.map(([name])=>{
  const files=readdirSync(out).filter(f=>f.endsWith('.air')&&f.startsWith('bench_ops_'+name+'_'))
  if(files.length!==1)throw Error('Missing AIR function '+name)
  const lib=out+'/'+name+'.metallib'
  execFileSync('xcrun',['metallib',out+'/'+files[0],'-o',lib],{stdio:'inherit'})
  return '@'+JSON.stringify(lib)
})
const dir='ggml/src/ggml-metal',header='ggml-metal-fusion.h',end='} ggml_metal_fusion_id;'
writeFileSync(out+'/'+header,replace(read(root+'/llama-src/'+dir+'/'+header),end,
  '    GGML_METAL_FUSION_STEP_ADD, GGML_METAL_FUSION_STEP_PAIR,\n'+end)+'\n#define LAB_AIR_TOKENS 1\n')
const selector=read('experiments/step_select.inc')
const bind=`
bool lab_step_bind(ggml_metal_encoder_t,const struct ggml_metal_buffer_id *,int,int,int);
bool lab_step_bind(ggml_metal_encoder_t enc,const struct ggml_metal_buffer_id *buffers,int n,int outputs,int slot) {
    static NSString *const paths[] = {${paths.join(', ')}};
    if (slot<0 || slot>=${paths.length}) return false;
    for (int i=0;i<n;i++) if (!buffers[i].metal || buffers[i].offs%4) return false;
    return lab_bind_air_outputs(enc,buffers,n,outputs,paths[slot],slot);
}`
const pair=replace(read('experiments/inline_check.inc'),'    const auto *a =',
  '    if (step_choice(6)<0 || !strncmp(nodes[0]->src[0]->name,"blk.32.",7)) return false;\n    const auto *a =')
const check=`
static bool step_add(const ggml_metal_fusion *,const ggml_tensor *const *nodes,
    const ggml_cgraph *,const int *,int,ggml_metal_fusion_mode mode) {
    auto *mm=nodes[0], *y=nodes[1];
    int kind=step_op(mm);
    if (kind<0 || kind>2 || step_choice(kind)<0) return false;
    auto *res=ggml_metal_mul_mat_add_residual(mm,y);
    if(!res)return false;
    return mode==GGML_METAL_FUSION_STRUCTURAL ||
        (!ggml_metal_fusion_overlap(y,mm->src[0]) && !ggml_metal_fusion_overlap(y,mm->src[1]) &&
         (y->data==res->data || !ggml_metal_fusion_overlap(y,res)));
}`
const table='static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {'
const delta='int ggml_metal_op_gated_delta_net(ggml_metal_op_t ctx, int idx) {'
const replay='    // replay of pending tokens, see ggml_gated_delta_net_ext'
const mul='int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {'
function patch(s){
  s=replace(s,delta,[selector,read('experiments/step_dispatch.inc'),read('experiments/step_delta.inc'),delta].join('\n'))
  s=replace(s,replay,'    if (step_delta(enc,op,bid_out,n_fuse==2))return n_fuse;\n'+replay)
  return replace(s,mul,mul+'\n    if (int used=step_try(ctx,idx))return used;')
}
build(dir,'ggml-metal',[
  ['ggml-metal-fusion.cpp','ggml-metal',s=>replace(s,table,[selector,pair,check,table].join('\n')+`
    { GGML_METAL_FUSION_STEP_ADD, ops_mul_mat_add, {}, false, step_add },
    { GGML_METAL_FUSION_STEP_PAIR, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {}, true, lab_verify_pair },`)],
  ['ggml-metal-device.m','ggml-metal',s=>s+'\n'+read('experiments/inline_device.inc')+bind],
  ['ggml-metal-ops.cpp','ggml-metal',patch],
],'libggml-metal.1.2.0.dylib')
for(const suffix of ['', '.1'])symlinkSync('libggml-metal.1.2.0.dylib',out+'/libggml-metal'+suffix+'.dylib')
