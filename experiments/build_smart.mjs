import {execFileSync} from 'node:child_process'
import {out,read,replace,build} from './m4_build.mjs'
import {profile} from './m4_stages.mjs'
import {firstText} from './q6_first.mjs'

function smart(s){
  s=profile(firstText(s))
  const struct='struct server_context_impl {'
  const variant=process.argv[3]==='spread'?'#define LAB_SPREAD 1\n':''
  s=replace(s,struct,variant+read('experiments/smart_mtp.inc')+'\n'+struct+`
    lab_smart_mtp smart;
    void smart_begin(server_slot &slot) {
        const auto prompt=slot.prompt.tokens.get_text_tokens();
        if (slots.size()==1 && ctx_dft) {
            smart.begin(ctx_dft,prompt,slot.task && !slot.task->is_parent() &&
                (!slot.task->params.cache_prompt || getenv("LAB_SINGLE_TURN")) &&
                slot.task->params.sampling.temp==0 && !slot.prompt.tokens.has_mtmd);
        }
        common_speculative_begin(spec.get(),slot.id,prompt);
    }`)
  s=replace(s,'            slot.reset();\n        }\n\n        // attach every slot',`            slot.reset();
        }
        if (params_base.n_parallel==1 && spec && ctx_dft && model_dft!=model_tgt)
            smart.init(ctx_dft);

        // attach every slot`)
  s=replace(s,'                queue_tasks.pop_deferred_task(id_slot);',`                if (smart.halted) {
                    slots[id_slot].prompt_clear(); // skipped draft KV can never be reused
                    smart.halted=false;
                }
                smart.enabled=false;
                queue_tasks.pop_deferred_task(id_slot);`)
  const begin='common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());'
  if(s.split(begin).length!==3) throw Error('Expected normal and deferred prompt completion')
  s=s.replaceAll(begin,'smart_begin(slot);')
  s=replace(s,'!slots[0].task->params.cache_prompt &&','(!slots[0].task->params.cache_prompt || getenv("LAB_SINGLE_TURN")) &&')
  s=replace(s,'const int n_draft_max = slot.get_n_draft_max();',
      'const int n_draft_max = smart.solo_step() ? 0 : slot.get_n_draft_max();')
  s=replace(s,'                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();',`                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();
                        smart.refresh(ctx_dft,slot.spec_prompt,slot.sampled);`)
  s=replace(s,'if (ret == 0 && spec && !lab_defer) {',
      'if (ret == 0 && spec && !lab_defer && (!smart.halted || batch.tokens[off].is_prompt)) {')
  s=replace(s,'                fprintf(stderr, "LAB_STAGE',`                if (!prompt) smart.observe(n_tokens,lab_accepted,lab_target,elapsed);
                if (smart.trace) fprintf(stderr, "LAB_STAGE`)
  if(process.argv[3]==='diagnostic'){
    // Pin the transition in both runs, then isolate skipping the KV mirror.
    s=replace(s,'halted=lab_shutdown(solo[1],elapsed,passes,hits);','halted=true;')
    const at='            if (ret == 0 && spec && !lab_defer && (!smart.halted || batch.tokens[off].is_prompt)) {'
    s=replace(s,at,read('experiments/smart_snapshot.inc')+'\n'+
        at.replace('!smart.halted','!smart.halted || getenv("LAB_KEEP_MIRROR")'))
  }
  return s
}
execFileSync('.cache/mojo/bin/mojo',['build','-O3','--emit','object','experiments/smart_mtp.mojo','-o',out+'/smart.o'],{stdio:'inherit'})
build('tools/server','llama-server-impl',[['server-context.cpp','server-context',smart]],'libllama-server-impl.dylib',[out+'/smart.o'])
