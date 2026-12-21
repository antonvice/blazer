// Hook only the single-block draft path in the pinned backend.
import {execFileSync} from 'node:child_process'
import {symlinkSync} from 'node:fs'
import {out,replace,build,read} from './m4_build.mjs'

const pilot=process.argv[3]==='pilot'
if(process.argv[3] && !pilot) throw Error('Expected no argument or pilot')

function instrument(s){
  const start=s.indexOf('struct common_speculative_impl_draft_mtp :')
  const end=s.indexOf('struct common_speculative_impl_ngram',start)
  if(start<0||end<start) throw Error('MTP implementation moved')
  let body=s.slice(start,end)
  const after=(a,b)=>{body=replace(body,a,a+'\n'+b)}
  after('struct common_speculative_impl_draft_mtp : public common_speculative_impl {',`
    lab_mtp_cost cost;
    bool price = false;`)
  after('    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {',
        '        cost = {}; price = false;')
  after('    bool process(const common_batch & batch_in) override {',
        '        if (price) cost.verified(batch_in.size());')
  after('            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match',`
            price = n_seq==1 && !chain_heads && !is_mem_shared && !params.probabilistic &&
                    params.n_min<=1 && params.n_max<=3 && dp.temp==0 && dp.n_max>0 && getenv("LAB_COST");
            if (price) cost.begin(std::min(dp.n_max,params.n_max), draft_full[seq_id]);`)
  body=replace(body,'if (params.n_max <= (int) result.size()) {',`if (price ? cost.stop(cur_p->data[0].p) : params.n_max <= (int) result.size()) {`)
  after('        if (chain_heads) {\n            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes\n        }',
        '        if (price && cost.width) cost.ready = ggml_time_us();')
  after('        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);',
        '        if (price) cost.accept(n_accepted);')
  const policy='static constexpr bool lab_cost_pilot = '+pilot+';\n'+read('experiments/cost.inc')
  return s.slice(0,start)+policy+'\n'+body+s.slice(end)
}

execFileSync('.cache/mojo/bin/mojo',['build','-O3','--emit','object','experiments/cost.mojo','-o',out+'/cost.o'],{stdio:'inherit'})
build('common','llama-common',[['speculative.cpp','llama-common',instrument]],'libllama-common.1.1.1.dylib',[out+'/cost.o'])
for(const f of ['libllama-common.1.dylib','libllama-common.dylib']) symlinkSync('libllama-common.1.1.1.dylib',out+'/'+f)
