// One fresh, streaming, single-slot prompt with a separate MTP model.
// The first target token needs no draft. Publish it before draft cache fill,
// but still finish the update before advancing any token or releasing the slot.
import {replace} from './m4_build.mjs'

export function firstText(s){
  const start='    bool decode(int32_t & n_batch, int32_t off) {'
  s=replace(s,start,`    bool lab_defer = false;
${start}
        lab_defer = false;`)
  const sync='            if (ret == 0 && spec) {\n                spec_ok = common_speculative_process_async(spec.get(), batch.view);'
  s=replace(s,sync,`            if (ret == 0 && spec && ctx_dft && getenv("LAB_EARLY") &&
                slots.size() == 1 && batch.tokens[off].is_prompt && has_output &&
                slots[0].state == SLOT_STATE_DONE_PROMPT && slots[0].can_speculate() &&
                slots[0].task && slots[0].task->need_sampling() && !slots[0].task->is_parent() &&
                slots[0].task->params.stream && !slots[0].task->params.cache_prompt &&
                slots[0].task->params.sampling.temp == 0 && batch.tokens[off].pos[0] == 0) {
                lab_defer = true;
            }
            if (ret == 0 && spec && !lab_defer) {
                const auto begin = ggml_time_us();
                spec_ok = common_speculative_process_async(spec.get(), batch.view);
                if (batch.tokens[off].is_prompt && has_output)
                    fprintf(stderr, "LAB_FILL normal %lld\\n", (long long)(ggml_time_us()-begin));`)
  const begin='                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());'
  s=replace(s,begin,'                    if (!lab_defer) common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());')
  const emit='            if (!process_token(result, slot)) {\n                // release slot because of stop condition'
  return replace(s,emit,`            const bool keep_going = process_token(result, slot);
            if (lab_defer) {
                lab_defer = false;
                const auto begin = ggml_time_us();
                if (!common_speculative_process_async(spec.get(), batch.view))
                    throw std::runtime_error("MTP prompt cache update failed");
                common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                fprintf(stderr, "LAB_FILL early %lld\\n", (long long)(ggml_time_us()-begin));
            }
            if (!keep_going) {
                // release slot because of stop condition`)
}
