import {replace} from './m4_build.mjs'
export function profile(s) {
  // Single slot, single microbatch. Observe existing synchronization points.
  s=replace(s,'    void update_slots() {',`    int64_t lab_draft = 0, lab_target = 0, lab_trim = 0;
    int lab_accepted = -1;
    void update_slots() {`)
  s=replace(s,'            scoped_timer t(t_pre_decode, n_pre_decode);',`            scoped_timer t(t_pre_decode, n_pre_decode);
            lab_draft = lab_target = lab_trim = 0;
            lab_accepted = -1;`)
  s=replace(s,'        try {\n            scoped_timer t(t_pre_decode',`        const int64_t lab_start = ggml_time_us();
        try {
            scoped_timer t(t_pre_decode`)
  s=replace(s,'                common_speculative_draft(spec.get());',`                const auto t0 = ggml_time_us();
                common_speculative_draft(spec.get());
                lab_draft += ggml_time_us()-t0;`)
  s=replace(s,'            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());',`            const auto t0 = ggml_time_us();
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());`)
  s=replace(s,'                llama_synchronize(ctx_tgt);\n            }\n\n            // TODO: avoid restoring',`                llama_synchronize(ctx_tgt);
                lab_target += ggml_time_us()-t0;
            }

            // TODO: avoid restoring`)
  s=replace(s,'            slot.stats.n_draft_accepted += n_accepted;',`            lab_accepted = (int)n_accepted;
            slot.stats.n_draft_accepted += n_accepted;`)
  s=replace(s,'                common_speculative_accept(spec.get(), slot.id, ids.size() - 1);\n                slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);',`                const auto t0 = ggml_time_us();
                common_speculative_accept(spec.get(), slot.id, ids.size() - 1);
                slot.mem.seq_rm(slot.id, slot.prompt.tokens.pos_next(), -1);
                lab_trim += ggml_time_us()-t0;`)
  s=replace(s,'                post_decode(n_tokens, off);',`                const bool prompt = batch.tokens[off].is_prompt;
                post_decode(n_tokens, off);
                const auto elapsed = ggml_time_us()-lab_start;
                fprintf(stderr, "LAB_STAGE [%d,%d,%d,%lld,%lld,%lld,%lld]\\n", int(prompt), n_tokens, lab_accepted,
                        (long long)lab_draft, (long long)lab_target, (long long)lab_trim, (long long)elapsed);`)
  return s
}
