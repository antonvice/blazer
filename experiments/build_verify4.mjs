// Isolated four-position kernels. Preserve ggml allocation and fusion checks.
import {execFileSync} from 'node:child_process'
import {writeFileSync,symlinkSync,readdirSync} from 'node:fs'
import {root,out,read,replace,build} from './m4_build.mjs'

const mojo=process.env.MOJO_GPU||'.cache/max/bin/mojo'
if(!execFileSync(mojo,['--version'],{encoding:'utf8'}).startsWith('Mojo 1.2.0 (2016d0cd)'))
  throw Error('Recheck the AIR pointer ABI before switching compilers')
function libraries(src,names){
  execFileSync(mojo,['build','-O3','--target-accelerator=apple-m4','--emit','air',
    'experiments/'+src+'.mojo','-o',out+'/'+src+'.bc'],{stdio:'inherit'})
  return names.map(name=>{
    const files=readdirSync(out).filter(f=>f.endsWith('.air')&&f.startsWith(src+'_'+src+'_'+name+'_'))
    if(files.length!==1)throw Error('Missing unique AIR file for '+name)
    const lib=out+'/'+name+'.metallib'
    execFileSync('xcrun',['metallib',out+'/'+files[0],'-o',lib],{stdio:'inherit'})
    return '@'+JSON.stringify(lib)
  })
}
const paths=libraries('verify4',['ffn1','ffn2','head1','head2','head4','narrow2','scale2','scale4'])
if(process.argv[3]==='mma')paths.push(...libraries('verify4_mma',['mma1','mma2','mma4']))
const bind=`
bool lab_bind_four(ggml_metal_encoder_t, const struct ggml_metal_buffer_id *, int, int);
bool lab_bind_four(ggml_metal_encoder_t enc, const struct ggml_metal_buffer_id *buf, int n, int slot) {
    static NSString *const paths[] = { ${paths.join(', ')} };
    if (slot<0 || slot>=${paths.length} || n!=(slot<2?4:3)) return false;
    for (int i=0;i<n;i++) if (!buf[i].metal || buf[i].offs%16) return false;
    return lab_bind_air(enc,buf,n,paths[slot],slot);
}`
const dir='ggml/src/ggml-metal', header='ggml-metal-fusion.h'
const end='} ggml_metal_fusion_id;'
writeFileSync(out+'/'+header,replace(read(root+'/llama-src/'+dir+'/'+header),end,'    GGML_METAL_FUSION_MOJO,\n'+end)+'\n#define LAB_AIR_TOKENS 4\n')
const table='static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {'
const mul='int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {'
const check=replace(read('experiments/inline_check.inc'),'    const auto *a =',
  '    if (!getenv("LAB_V4_FFN")) return false;\n    const auto *a =')
build(dir,'ggml-metal',[
  ['ggml-metal-fusion.cpp','ggml-metal',s=>replace(s,table,check+'\n'+table+
    '\n    { GGML_METAL_FUSION_MOJO, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {}, true, lab_verify_pair },')],
  ['ggml-metal-device.m','ggml-metal',s=>s+'\n'+read('experiments/inline_device.inc')+bind],
  ['ggml-metal-ops.cpp','ggml-metal',s=>replace(s,mul,read('experiments/verify4_dispatch.inc')+'\n'+mul+
    '\n    int four_nodes=1;\n    if (lab_four(ctx,idx,four_nodes)) return four_nodes;')],
],'libggml-metal.1.2.0.dylib')
for(const suffix of ['', '.1'])symlinkSync('libggml-metal.1.2.0.dylib',out+'/libggml-metal'+suffix+'.dylib')
