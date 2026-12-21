// The pinned fork already ranks draft tokens, remaps logits and falls back.
// Only opt the M4's plain shared/mapped Q6_K weights into that code path.
import {symlinkSync,mkdirSync,writeFileSync,readdirSync} from 'node:fs'
import {execFileSync} from 'node:child_process'
import {dirname} from 'node:path'
import {build,out,replace,root,read} from './m4_build.mjs'

const anchor='plain = reg == "CUDA" || reg == "ROCm" || reg == "MUSA" || reg == "Vulkan";'
const changes=[], extra=[]
if(process.argv[3]==='catchup'){
  const src=root+'/llama-src/src/models/qwen35.cpp'
  const unity=root+'/build/src/CMakeFiles/llama.dir/Unity'
  const unit=readdirSync(unity).find(f=>f.endsWith('.cxx')&&read(unity+'/'+f).includes(src))
  if(!unit) throw Error('Missing Qwen35 compilation unit')
  mkdirSync(out+'/Unity')
  let qwen=replace(read(src),'#include "models.h"',`#include "${dirname(src)}/models.h"
#include "llama-kv-cache.h"
struct lab_node_builder;
extern "C" void lab_mtp_catchup(lab_node_builder *, ggml_cgraph *, ggml_context *,
    ggml_tensor *, ggml_tensor *, int64_t, int64_t, int64_t);`)
  if(process.argv[4]==='gated'){
    // Keep the independent gate projection outside the RMS/SiLU chain.
    // Expand before allocation so ggml owns all cache and buffer lifetimes.
    const norm='    ggml_tensor * attn_out_norm = build_norm_gated('
    qwen=replace(qwen,norm,'    if (n_seq_tokens == 1 && n_seqs == 1 && z->ne[0] == 4096) ggml_build_forward_expand(gf, z);\n'+norm)
  }
  const at=qwen.indexOf('llama_model_qwen35::graph_mtp::graph_mtp(')
  if(at<0) throw Error('Missing single-block drafter')
  let mtp=replace(qwen.slice(at),'    ggml_tensor * inp_out_ids = build_inp_out_ids();','')
  const key='    cb(Qcur_full, "mtp_Qcur_full", il);'
  mtp=replace(mtp,key,read('experiments/mtp_catchup.inc')+'\n'+key)
  writeFileSync(out+'/qwen35.cpp',qwen.slice(0,at)+mtp)
  changes.push(['Unity/'+unit,'llama',s=>replace(s,src,out+'/qwen35.cpp')])
  execFileSync('.cache/mojo/bin/mojo',['build','-O3','--emit','object','experiments/mtp_catchup.mojo','-o',out+'/cache.o'],{stdio:'inherit'})
  extra.push(out+'/cache.o')
}
changes.push(['llama-model.cpp','llama',s=>replace(s,anchor,anchor+`
        if (reg == "MTL" && env && src->type == GGML_TYPE_Q6_K && src->ne[0] == 2560 && n_vocab == 248320) {
            const std::string name = ggml_backend_buft_name(buft);
            plain = name == "MTL0" || name == "MTL0_Mapped";
            fprintf(stderr, "LAB_SHORTLIST source=%s enabled=%d max=%d\\n", name.c_str(), int(plain), n_max);
        }`)])
build('src','llama',changes,'libllama.1.1.1.dylib',extra)
for (const f of ['libllama.1.dylib','libllama.dylib']) symlinkSync('libllama.1.1.1.dylib',out+'/'+f)
