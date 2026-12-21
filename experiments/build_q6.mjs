// Build an isolated Metal backend against the same pinned ggml objects.
import {execFileSync} from 'node:child_process'
import {readdirSync,symlinkSync} from 'node:fs'
import {out,read,replace,build} from './m4_build.mjs'
const mojo=process.env.MOJO_GPU||'.cache/max/bin/mojo'
if(!execFileSync(mojo,['--version'],{encoding:'utf8'}).startsWith('Mojo 1.2.0 (2016d0cd)'))
  throw Error('Recheck Metal device-pointer ABI with this compiler')
execFileSync(mojo,['build','-O3','--target-accelerator=apple-m4','--emit','air','experiments/q6_air.mojo','-o',out+'/head.bc'],{stdio:'inherit'})
const functions=['pair4','pair2','tiled','single','four','narrow','compact','first']
const paths=functions.map(name=>{
  const files=readdirSync(out).filter(f=>f.endsWith('.air')&&f.startsWith('head_q6_air_'+name+'_'))
  if(files.length!==1)throw Error('Expected a single AIR file for '+name)
  const lib=out+'/'+name+'.metallib'
  execFileSync('xcrun',['metallib',out+'/'+files[0],'-o',lib],{stdio:'inherit'})
  return '@'+JSON.stringify(lib)
})
const bind=`
bool lab_bind_q6(ggml_metal_encoder_t, const struct ggml_metal_buffer_id *, int);
bool lab_bind_q6(ggml_metal_encoder_t enc, const struct ggml_metal_buffer_id *buffers, int slot) {
    static NSString *const paths[] = { ${paths.join(', ')} };
    return slot >= 0 && slot < ${paths.length} && lab_bind_air(enc, buffers, 3, paths[slot], slot);
}`
const op='int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {'
build('ggml/src/ggml-metal','ggml-metal',[
  ['ggml-metal-device.m','ggml-metal',s=>s+'\n'+read('experiments/inline_device.inc')+bind],
  ['ggml-metal-ops.cpp','ggml-metal',s=>replace(s,op,read('experiments/q6_dispatch.inc')+'\n'+op+
    '\n    if (lab_q6(ctx, ctx->node(idx))) return 1;')],
],'libggml-metal.1.2.0.dylib')
for(const suffix of ['', '.1'])symlinkSync('libggml-metal.1.2.0.dylib',out+'/libggml-metal'+suffix+'.dylib')
