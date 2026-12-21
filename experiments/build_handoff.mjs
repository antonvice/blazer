// Relink the isolated compact model with the same two catch-up objects.
import {mkdirSync, readdirSync, symlinkSync, writeFileSync} from 'node:fs'
import {resolve,dirname} from 'node:path'
import {execFileSync} from 'node:child_process'
import {root,out,build,replace,read} from './m4_build.mjs'

const kv=resolve(process.argv[3]||'.cache/traffic/kv')
const units=root+'/build/src/CMakeFiles/llama.dir/Unity'
const unit=src=>{
  const names=readdirSync(units).filter(f=>f.endsWith('.cxx') && read(units+'/'+f).includes('/'+src))
  if(names.length!==1)throw Error('Unexpected compilation units for '+src)
  return 'Unity/'+names[0]
}
const qwen=unit('models/qwen35.cpp')
const delta=unit('models/delta-net-base.cpp')
const src=root+'/llama-src/src/models/delta-net-base.cpp'
mkdirSync(out+'/Unity')
const base=replace(read(src),'#include "models.h"','#include "'+dirname(src)+'/models.h"')
// For keep=false, llama_memory_recurrent::find_slot sets rs_pend to zero.
// Still consume the previous step's pending inputs. Only elide the four
// writes of k, v, gate and beta that cannot be replayed on the next step.
writeFileSync(out+'/delta.cpp',replace(base,'    store_inputs();',`    if (keep || !getenv("LAB_TRIM_PENDING")) {
        store_inputs();
    } else if (il == 0 && getenv("LAB_HANDOFF_TRACE")) {
        fprintf(stderr, "LAB_TRIM [%lld,%lld]\\n", (long long)n_seq_tokens, (long long)n_pend);
    }`))

function graph(s){
  const at='void llm_graph_context::build_h_nextn_dev() const {'
  s=replace(s,at,read('experiments/handoff.inc')+'\n'+at)
  const marker='    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);'
  return replace(s,marker,marker+`
    if (getenv("LAB_DIRECT") && cparams.n_seq_max == 1 && n_layer == 32 &&
        src->type == GGML_TYPE_F32 && src->ne[0] == 2560 && src->ne[1] == n_tokens &&
        !src->view_src && !src->data && !src->buffer && src->op == GGML_OP_MUL &&
        src->src[0]->op == GGML_OP_RMS_NORM && ggml_is_contiguous(src) &&
        h_nextn_dev->type == src->type && src->nb[1] == h_nextn_dev->nb[1] &&
        h_nextn_dev->ne[1] > cparams.n_batch && h_nextn_dev->buffer &&
        std::string(ggml_backend_buffer_name(h_nextn_dev->buffer)) == "MTL0") {
        auto guard = std::make_unique<lab_handoff_guard>(cparams.n_batch,src->nb[1]);
        guard->offset = guard->plan(ubatch);
        if (guard->offset >= 0) {
            src->view_src = h_nextn_dev;
            src->view_offs = guard->offset;
            GGML_ASSERT(ggml_backend_view_init(src) == GGML_STATUS_SUCCESS);
            ggml_build_forward_expand(gf, src);
            res->add_input(std::move(guard));
            return;
        }
    }
    if (getenv("LAB_HANDOFF_TRACE"))
        fprintf(stderr, "LAB_SCATTER [%lld,%d]\\n", (long long)n_tokens, int(src->op));`)
}
execFileSync('.cache/mojo/bin/mojo',['build','-O3','--emit','object','experiments/handoff.mojo','-o',out+'/handoff.o'],{stdio:'inherit'})
build('src','llama',[
  [delta,'llama',s=>replace(s,src,out+'/delta.cpp')],
  ['llama-graph.cpp','llama',graph],
],'libllama.1.1.1.dylib',[kv+'/cache.o',out+'/handoff.o'],{
  'llama-model.cpp.o':kv+'/llama-model.cpp.o',[qwen+'.o']:kv+'/'+qwen+'.o'
})
for(const f of ['libllama.1.dylib','libllama.dylib'])symlinkSync('libllama.1.1.1.dylib',out+'/'+f)
