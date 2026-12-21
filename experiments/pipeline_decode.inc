            // Submit one extra position only for a plain greedy single-slot
            // request. The token value for this extra step comes from Metal.
            auto & s = slots.front();
            static const bool enabled = getenv("LAB_PIPE") && atoi(getenv("LAB_PIPE")) == 1;
            const bool pair = enabled && !spec && !mctx && slots.size()==1 &&
                batch.size()==1 && has_output && !batch.tokens[0].is_prompt &&
                s.state==SLOT_STATE_GENERATING && s.gpu_argmax_on && s.smpl &&
                common_sampler_gpu_argmax_eligible(s.smpl.get()) &&
                s.task->type==SERVER_TASK_TYPE_COMPLETION && !s.task->params.cache_prompt &&
                !s.task->params.sampling.backend_sampling && !s.task->is_child() && s.lora.empty() &&
                s.n_remaining()>=2 && s.prompt.tokens.pos_next()+2 < s.n_ctx;
            lab_first = LLAMA_TOKEN_NULL;
            if (pair) lab_begin_pair();
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (pair) {
                int early = 0;
                if (ret == 0 && lab_device_token_pending()) {
                    auto * next = llama_batch_ext_init(ctx_tgt);
                    const llama_pos pos = s.prompt.tokens.pos_next();
                    const int idx = next ? llama_batch_ext_add_token(next, s.id, 0) : -1;
                    const bool valid = idx==0 && llama_batch_ext_set_pos(next,idx,&pos) &&
                        llama_batch_ext_set_output_logits(next,idx,true);
                    const int second = valid ? llama_process(ctx_tgt,LLAMA_PROCESS_TYPE_DECODE,next) : -1;
                    if (next) llama_batch_ext_free(next);
                    lab_first = lab_end_pair(&early);
                    if (second != 0 || lab_first < 0 || lab_first >= llama_vocab_n_tokens(llama_model_get_vocab(model_tgt))) {
                        llama_synchronize(ctx_tgt);
                        s.prompt_clear();
                        throw std::runtime_error("device feedback failed");
                    }
                    if (getenv("LAB_PIPE_TRACE") || s.stats.n_gen == 1) {
                        fprintf(stderr, "LAB_PIPE_PAIR pos=%d first=%d early=%d\n", int(pos), int(lab_first), early);
                    }
                } else {
                    lab_end_pair(&early);
                }
            }
            if (ret == 0 && has_output && lab_first == LLAMA_TOKEN_NULL) {
                llama_synchronize(ctx_tgt);
            }
