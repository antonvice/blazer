// Adjust the MTP loop itself. Truncating the returned vector would leave
// extra GPU submissions in place. The target's accept and trim logic is unchanged.
import {execFileSync} from 'node:child_process'
import {symlinkSync} from 'node:fs'
import {out,replace,build} from './m4_build.mjs'
import {firstText} from './q6_first.mjs'

function adaptive(s) {
  const start=s.indexOf('struct common_speculative_impl_draft_mtp :')
  const end=s.indexOf('struct common_speculative_impl_ngram', start)
  if(start<0 || end<0)throw Error('MTP implementation moved')
  let body=s.slice(start,end)
  const open='struct common_speculative_impl_draft_mtp : public common_speculative_impl {'
  body=replace(body,open,`extern "C" int32_t lab_draft_limit(int32_t, int32_t, int32_t);
${open}
    // This overlay is for the single-slot compact server. Avoid shared history
    // for parallel slots, chained heads and probabilistic drafting.
    int32_t history = 6;
    int32_t budget = 0;
    bool adapt() const {
        return n_seq==1 && !chain_heads && !params.probabilistic && params.n_min<=1 &&
               params.n_max<=3 && getenv("LAB_ADAPTIVE");
    }`)
  const reset='        // reset here rather than per round, or two identical requests differ'
  body=replace(body,reset,'        history = 6; // seed recent accepted counts with 1 and 2\n'+reset)
  const planned='            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match'
  body=replace(body,planned,`            budget = params.n_max;
            if (adapt()) {
                const bool full = draft_head_fallback && draft_full[seq_id];
                const int limit = dp.n_max > 0 ? std::min(dp.n_max,params.n_max) : params.n_max;
                budget = lab_draft_limit(history, full, limit);
                if (getenv("LAB_POLICY_TRACE"))
                    fprintf(stderr,"LAB_BUDGET %d %d %d %d\\n",history,int(full),limit,budget);
            }
`+planned)
  body=replace(body,'if (params.n_max <= (int) result.size())','if (budget <= (int) result.size())')
  const update='        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);'
  body=replace(body,update,`        if (adapt()) history = ((history & 3) << 2) | std::min<int32_t>(3,n_accepted);
`+update)
  return s.slice(0,start)+body+s.slice(end)
}
execFileSync('.cache/mojo/bin/mojo',['build','-O3','--emit','object','experiments/adaptive.mojo','-o',out+'/policy.o'],{stdio:'inherit'})
build('common','llama-common',[['speculative.cpp','llama-common',adaptive]],'libllama-common.1.1.1.dylib',[out+'/policy.o'])
for(const f of ['libllama-common.1.dylib','libllama-common.dylib'])symlinkSync('libllama-common.1.1.1.dylib',out+'/'+f)
build('tools/server','llama-server-impl',[['server-context.cpp','server-context',firstText]],'libllama-server-impl.dylib')
