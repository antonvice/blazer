// Recompile the existing smart server with the same preprocessor settings.
import {out,read,replace,build} from './m4_build.mjs'
import {resolve} from 'node:path'
const base=resolve(process.argv[3]||'.cache/polyglot/smart')
function instrument(){
  let s=read(base+'/server-context.cpp')
  const key='struct server_context_impl {'
  s=replace(s,key,read('experiments/solo_profile.inc')+'\n'+key+`
    lab_solo_profile solo;
    bool split=getenv("LAB_GROUPS")!=nullptr;
    bool replay=getenv("LAB_REPLAY")!=nullptr;`)
  s=replace(s,'        llama_init = common_init_from_params(params_base);',`
        if (split || replay) {
            params_base.cb_eval = lab_solo_profile::visit;
            params_base.cb_eval_user_data = &solo;
        }
        llama_init = common_init_from_params(params_base);`)
  const start='            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());'
  s=replace(s,start,`
            const auto &item=batch.tokens[off];
            int pos=item.pos[0];
            solo={};
            solo.pos=pos;
            solo.replay=replay && !item.is_prompt;
            solo.active=split && !item.is_prompt && batch.view.size()==1 &&
                ((pos>=192 && pos<200) || (pos>=512 && pos<520));
            solo.start=t0;
`+start)
  const end='                lab_target += ggml_time_us()-t0;'
  s=replace(s,end,end+`
                solo.finish();
                fprintf(stderr,"SOLO_STEP [%d,%d,%d,%d,%d]\\n", pos, int(item.is_prompt),
                        int(batch.view.size()), int(smart.halted),int(item.token));`)
  return s
}
build('tools/server','llama-server-impl',[['server-context.cpp','server-context',instrument]],
    'libllama-server-impl.dylib',[base+'/smart.o'])
