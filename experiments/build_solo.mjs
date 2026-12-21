// Export one function per specialization and reuse the pinned Metal fusion guard.
import {execFileSync} from 'node:child_process'
import {writeFileSync, symlinkSync, readdirSync} from 'node:fs'
import {root,out,read,replace,build} from './m4_build.mjs'
const mojo=process.env.MOJO_GPU||'.cache/max/bin/mojo'
if(!execFileSync(mojo,['--version'],{encoding:'utf8'}).startsWith('Mojo 1.2.0 (2016d0cd)'))
  throw Error('Recheck Mojo pointer ABI')
const variants=[]
if(process.argv[3]==='groups'){
  for(const [rows,split] of [[1,false],[2,false],[1,true]])for(const threads of [32,64,128])
    variants.push({name:(split?'split':'row'+rows)+'g'+threads,n:8,rows,words:true,split,threads})
}else{
  for(const words of [false,true])for(const n of [4,8])for(const rows of [1,2])
    variants.push({name:(words?'word':'byte')+n+'x'+rows,n,rows,words,split:false,threads:128})
}
const source=`from max.gpu.host import DeviceContext
from solo_air import Bytes, Floats, Out, stream
`+variants.map(({name,n,rows,words,split})=>`
def ${name}(g: Bytes, u: Bytes, x: Floats, y: Out):
    stream[${n}, ${rows}, ${words?'True':'False'}, ${split?'True':'False'}](g, u, x, y)
`).join('')+`
def main() raises:
    var ctx = DeviceContext()
`+variants.map(v=>'    _ = ctx.compile_function['+v.name+']()\n').join('')
writeFileSync(out+'/sweep.mojo',source)
writeFileSync(out+'/variants.json',JSON.stringify(variants,null,2)+'\n')
execFileSync(mojo,['build','-I','experiments','--target-accelerator=apple-m4','--emit','air','-O3',
  out+'/sweep.mojo','-o',out+'/solo.bc'],{stdio:'inherit'})
const paths=variants.map(({name})=>{
  const air=readdirSync(out).filter(f=>f.endsWith('.air') && f.startsWith('solo_sweep_'+name+'_'))
  if(air.length!==1)throw Error('Missing AIR kernel '+name)
  const lib=out+'/'+name+'.metallib'
  execFileSync('xcrun',['metallib',out+'/'+air[0],'-o',lib],{stdio:'inherit'})
  return '@'+JSON.stringify(lib)
})
const bind=`
bool lab_bind_verify(ggml_metal_encoder_t,const struct ggml_metal_buffer_id *,int);
bool lab_bind_verify(ggml_metal_encoder_t enc,const struct ggml_metal_buffer_id *buffers,int slot) {
    static NSString *const paths[] = {${paths.join(', ')}};
    return slot >= 0 && slot < ${paths.length} && lab_bind_air(enc,buffers,4,paths[slot],slot);
}`
const dir='ggml/src/ggml-metal'
const header='ggml-metal-fusion.h'
const end='} ggml_metal_fusion_id;'
writeFileSync(out+'/'+header,replace(read(root+'/llama-src/'+dir+'/'+header),end,'    GGML_METAL_FUSION_MOJO,\n'+end)+`
#define LAB_AIR_TOKENS 1
#include <stdlib.h>
static inline int lab_solo_slot(void) {
    const char *v = getenv("LAB_SOLO");
    return v && v[0] >= '0' && v[0] < '0'+${paths.length} && !v[1] ? v[0]-'0' : -1;
}
`)
const table='static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {'
const mul='int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {'
// The 4B checkpoint also has a compatible draft head at layer 32. Keep it unchanged.
const check='#include <cstring>\n'+replace(read('experiments/inline_check.inc'),'    const auto *a =',
  `    if (lab_solo_slot()<0 || !std::strncmp(nodes[0]->src[0]->name,"blk.32.",7)) return false;
    const auto *a =`)
let dispatch=replace(read('experiments/inline_dispatch.inc'),'_id *buffers);','_id *buffers,int slot);')
dispatch=replace(dispatch,'    if (!lab_bind_verify(ctx->enc, buffers)) return false;',`    int slot=lab_solo_slot();
    static constexpr int threads[]={${variants.map(v=>v.threads).join(',')}};
    static constexpr int tiles[]={${variants.map(v=>v.rows*v.threads/(v.split?16:32)).join(',')}};
    if (!lab_bind_verify(ctx->enc, buffers, slot)) return false;`)
dispatch=replace(dispatch,'9216/8, 1, 1, 128','9216/tiles[slot], 1, 1, threads[slot]').replace(/    \/\/ Four SIMD groups.*\n/,'')
build(dir,'ggml-metal',[
  ['ggml-metal-fusion.cpp','ggml-metal',s=>replace(s,table,check+'\n'+table+
    '\n    { GGML_METAL_FUSION_MOJO, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {}, true, lab_verify_pair },')],
  ['ggml-metal-device.m','ggml-metal',s=>s+'\n'+read('experiments/inline_device.inc')+bind],
  ['ggml-metal-ops.cpp','ggml-metal',s=>replace(s,mul,dispatch+'\n'+mul+`
    if (ctx->use_fusion() && ctx->node(idx)->ne[1]==1 && ctx->node(idx)->src[0]->type==GGML_TYPE_Q4_K) {
        int n=1;
        auto *f=ctx->can_fuse(idx,GGML_METAL_FUSION_FULL,&n);
        if (f && ggml_metal_fusion_get_id(f)==GGML_METAL_FUSION_MOJO && lab_dispatch_verify(ctx,idx)) {
            ctx->count_fusions(f);
            return n;
        }
    }`)],
],'libggml-metal.1.2.0.dylib')
for(const suffix of ['', '.1'])symlinkSync('libggml-metal.1.2.0.dylib',out+'/libggml-metal'+suffix+'.dylib')
