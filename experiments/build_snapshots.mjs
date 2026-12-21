// Keep diagnostic I/O out of the measured server.
import {symlinkSync} from 'node:fs'
import {read,replace,build,out} from './m4_build.mjs'
const traffic=process.argv[3]==='traffic'
if(traffic){
  const start='enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {'
  build('ggml/src/ggml-metal','ggml-metal',[
    ['ggml-metal-context.m','ggml-metal',s=>replace(s,start,start+'\n'+read('experiments/traffic_graph.inc'))]
  ],'libggml-metal.1.2.0.dylib')
  for(const f of ['libggml-metal.1.dylib','libggml-metal.dylib']) symlinkSync('libggml-metal.1.2.0.dylib',out+'/'+f)
}
const before='            if (ret == 0 && spec) {\n                spec_ok = common_speculative_process_async(spec.get(), batch.view);'
const end='            slot.print_timings_tg();\n\n            SLT_DBG(slot, "accepted %d/%d draft tokens'
build('tools/server','llama-server-impl',[
  ['server-context.cpp','server-context',s=>{
    if(traffic){
      s=replace(s,before,read('experiments/traffic_prompt.inc')+'\n'+before)
      const sync='        // the draft decode of this batch ran during the sampling above, collect its outputs\n        common_speculative_sync(spec.get());'
      s=replace(s,sync,sync+`
        // The async update has finished. Dump the one-slot draft cache after each batch.
        if (ctx_dft && getenv("LAB_VERIFY_DUMP")) {
            static int index = 0;
            const auto file = std::string(getenv("LAB_VERIFY_DUMP")) + "/draft-" + std::to_string(index++) + ".state";
            std::vector<uint8_t> state(llama_state_seq_get_size(ctx_dft, 0));
            GGML_ASSERT(!state.empty() && llama_state_seq_get_data(ctx_dft, state.data(), state.size(), 0) == state.size());
            auto *f = fopen(file.c_str(), "wbx");
            if (!f || fwrite(state.data(), 1, state.size(), f) != state.size() || fclose(f))
                throw std::runtime_error("draft cache snapshot failed");
        }`)
    }
    return replace(s,end,read('experiments/inline_snapshot.inc')+'\n'+end)
  }]
], 'libllama-server-impl.dylib')
