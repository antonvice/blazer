// Build an opt-in ggml Metal library, keeping the native build untouched.
import {execFileSync} from 'node:child_process'
import {writeFileSync, symlinkSync, readdirSync} from 'node:fs'
import {root,out,read,replace,build} from './m4_build.mjs'

function compile(tool, ...args) {
  execFileSync(tool,args,{stdio:'inherit'})
}
const mojo=process.env.MOJO_GPU || '.cache/max/bin/mojo'
const single=process.argv[3]==='single'
if(process.argv[3] && !single) throw Error('Optional mode must be single')
if(!execFileSync(mojo,['--version'],{encoding:'utf8'}).startsWith('Mojo 1.2.0 (2016d0cd)'))
  throw Error('Verify the Metal pointer ABI before changing the Mojo compiler')
compile(mojo,'build','--target-accelerator=apple-m4','--emit','air','-O3',
  single?'experiments/decode_air.mojo':'experiments/verify_air.mojo','-o',out+'/verify.bc')
const air = readdirSync(out).filter(name=>name.endsWith('.air'))
if(air.length!==1 || !air[0].startsWith('verify_m4_verify_verify_')) throw Error('Expected just the Mojo verification kernel')
const library = out+'/verify.metallib'
compile('xcrun','metallib',out+'/'+air[0],'-o',library)

const dir='ggml/src/ggml-metal'
const header='ggml-metal-fusion.h'
const end='} ggml_metal_fusion_id;'
writeFileSync(out+'/'+header,replace(read(root+'/llama-src/'+dir+'/'+header),end,'    GGML_METAL_FUSION_MOJO,\n'+end)+
  '\n#define LAB_AIR_TOKENS '+(single?1:2)+'\n')
const table='static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {'
const mul='int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {'
function dispatch(s){
  return replace(s,mul,read('experiments/inline_dispatch.inc')+'\n'+mul+`
    if (ctx->use_fusion() && ctx->node(idx)->ne[1] == LAB_AIR_TOKENS && ctx->node(idx)->src[0]->type == GGML_TYPE_Q4_K) {
        int n = 1;
        auto *f = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (f && ggml_metal_fusion_get_id(f) == GGML_METAL_FUSION_MOJO && lab_dispatch_verify(ctx, idx)) {
            ctx->count_fusions(f);
            return n;
        }
    }`)
}
build(dir,'ggml-metal',[
  ['ggml-metal-fusion.cpp','ggml-metal',s=>replace(s,table,read('experiments/inline_check.inc')+'\n'+table+
    '\n    { GGML_METAL_FUSION_MOJO, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {}, true, lab_verify_pair },')],
  ['ggml-metal-device.m','ggml-metal',s=>s+'\n#define LAB_AIR_LIBRARY @'+JSON.stringify(library)+'\n'+read('experiments/inline_device.inc')],
  ['ggml-metal-ops.cpp','ggml-metal',dispatch],
],'libggml-metal.1.2.0.dylib')
for(const suffix of ['', '.1']) symlinkSync('libggml-metal.1.2.0.dylib',out+'/libggml-metal'+suffix+'.dylib')
