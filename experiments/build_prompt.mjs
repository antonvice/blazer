// Opt-in Metal backend. All other graph operations use the pinned build.
import {execFileSync} from 'node:child_process'
import {readdirSync,symlinkSync} from 'node:fs'
import {out,read,replace,build} from './m4_build.mjs'

const mojo=process.env.MOJO_GPU||'.cache/max/bin/mojo'
if(!execFileSync(mojo,['--version'],{encoding:'utf8'}).startsWith('Mojo 1.2.0 (2016d0cd)'))
  throw Error('Recheck the AIR pointer and scalar ABI before switching toolchains')
function libraries(src,names){
  execFileSync(mojo,['build','-O3','--target-accelerator=apple-m4','--emit','air','experiments/'+src+'.mojo','-o',out+'/'+src+'.bc'],{stdio:'inherit'})
  return names.map(name=>{
    const files=readdirSync(out).filter(f=>f.startsWith(src+'_'+src+'_'+name+'_')&&f.endsWith('.air'))
    if(files.length!==1)throw Error('Expected a single AIR program for '+name)
    const lib=out+'/'+name+'.metallib'
    execFileSync('xcrun',['metallib',out+'/'+files[0],'-o',lib],{stdio:'inherit'})
    return '@'+JSON.stringify(lib)
  })
}
const paths=libraries('prompt_air',['one','two','four','act4','act8','expand'])
if(process.argv[3]==='fused')paths.push(...libraries('fused_air',['tile16','tile32','wide16','wide32','shared','padded','ping','block8','block8x2']))
function patch(s){
  const glu='int ggml_metal_op_glu(ggml_metal_op_t ctx, int idx) {'
  s=replace(s,glu,read('experiments/prompt_dispatch.inc')+'\n'+glu+
    '\n    if (lab_prompt_activate(ctx->enc, ctx->node(idx))) return 1;')
  const replay='    // replay of pending tokens, see ggml_gated_delta_net_ext'
  s=replace(s,replay,'    if (lab_prompt_delta(enc,op,bid_out,n_fuse==2)) return n_fuse;\n'+replay)
  const mm='        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);'
  const start=s.indexOf(mm),stop=s.indexOf('        const size_t smem',start)
  if(start<0||stop<start)throw Error('Unexpected mul_mm implementation')
  const body=s.slice(start,stop)
  const bind='        ggml_metal_encoder_set_pipeline(enc, pipeline);'
  const source='ggml_metal_get_buffer_id(op->src[0])'
  const changed=replace(replace(body,mm,'        if (lab_prompt_fused(enc,op)) return 1;'),source,'weight')
  return replace(s,body,replace(changed,bind,`        auto weight = ggml_metal_get_buffer_id(op->src[0]);
        auto *desc=op;
        ggml_tensor copy, expanded;
        if (lab_prompt_half(enc,op,&weight)) {
            copy=*op;
            expanded=*op->src[0];
            expanded.type=GGML_TYPE_F16;
            expanded.nb[0]=sizeof(uint16_t);
            expanded.nb[1]=args.nb01=ne00*sizeof(uint16_t);
            expanded.nb[2]=expanded.nb[3]=args.nb02=args.nb03=ne01*args.nb01;
            copy.src[0]=&expanded;
            desc=&copy;
        }
        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib,desc);
`+bind))
}
// Submit the first 64 nodes early, then return to the stock chunk size.
// The existing loop still extends each boundary to preserve fused groups.
function firstChunk(s){
  const chunk='            const int n_nodes_chunk = 256;'
  s=replace(s,chunk,`            const int n_nodes_chunk = 256;
            int first = n_nodes_chunk;
            if (getenv("LAB_FIRST_CHUNK") && gf->n_nodes > n_nodes_chunk) {
                for (int j=0;j<gf->n_nodes;j++) {
                    const struct ggml_tensor *y=ggml_graph_node(gf,j);
                    if (y->op!=GGML_OP_MUL_MAT) continue;
                    if (y->ne[1]>=32 && y->ne[1]<=512 && y->src[0]->type==GGML_TYPE_Q4_K &&
                        y->ne[0]==9216 && y->src[0]->ne[0]==2560 && strstr(y->src[0]->name,".ffn_")) {
                        first = 64;
                        fprintf(stderr,"LAB_FIRST_CHUNK %d %lld\\n", first, (long long)y->ne[1]);
                        break;
                    }
                }
            }`)
  return replace(s,'MIN(i0 + n_nodes_chunk, gf->n_nodes)','MIN(i0 + (i0 == 0 ? first : n_nodes_chunk), gf->n_nodes)')
}
build('ggml/src/ggml-metal','ggml-metal',[
  ...(process.argv[3]==='fused'?[['ggml-metal-context.m','ggml-metal',firstChunk]]:[]),
  ['ggml-metal-device.m','ggml-metal',s=>s+'\n'+read('experiments/inline_device.inc')+'\n'+
      replace(read('experiments/prompt_device.inc'),'LAB_PROMPT_LIBRARIES',paths.join(', '))],
  ['ggml-metal-ops.cpp','ggml-metal',patch],
],'libggml-metal.1.2.0.dylib')
for(const suffix of ['', '.1'])symlinkSync('libggml-metal.1.2.0.dylib',out+'/libggml-metal'+suffix+'.dylib')
