            // Dedicated one-slot test process only. Read after the retained
            // prefix is known, including any rollback, outside the timing run.
            static bool saved[4] = {};
            const size_t lab_width = getenv("LAB_V4_DUMP") ? 3 : 1;
            if (n_draft == lab_width && n_accepted <= lab_width && !saved[n_accepted]) {
                const char *dir = getenv("LAB_VERIFY_DUMP");
                GGML_ASSERT(dir && spec_i_batch.size() == lab_width+1);
                const std::string base = std::string(dir) + (lab_width==3 ? "/kept-"+std::to_string(n_accepted) :
                                                           (n_accepted ? "/accepted" : "/rejected"));
                auto write = [&](const char *suffix, const void *bytes, size_t len) {
                    auto *f = fopen((base + suffix).c_str(), "wbx");
                    if (!f || fwrite(bytes, 1, len, f) != len || fclose(f)) throw std::runtime_error("snapshot write failed");
                };
                const auto *vocab_tgt = llama_model_get_vocab(model_tgt);
                const size_t n = llama_vocab_n_tokens(vocab_tgt);
                const char *suffixes[] = {".first.f32",".second.f32",".third.f32",".fourth.f32"};
                for (size_t i = 0; i <= lab_width; ++i) {
                    const float *logits = llama_get_logits_ith(slot.ctx_tgt, spec_i_batch[i]);
                    GGML_ASSERT(logits);
                    write(suffixes[i], logits, n*sizeof(float));
                }
                const auto flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                std::vector<uint8_t> state(llama_state_seq_get_size_ext(slot.ctx_tgt, slot.id, flags));
                GGML_ASSERT(!state.empty() && llama_state_seq_get_data_ext(slot.ctx_tgt, state.data(), state.size(), slot.id, flags) == state.size());
                write(".state", state.data(), state.size());
                fprintf(stderr, "LAB_SNAPSHOT accepted=%zu pos=%d sampled=%d bytes=%zu\n", n_accepted, int(slot.prompt.tokens.pos_next()), int(slot.sampled), state.size());
                saved[n_accepted] = true;
            }
