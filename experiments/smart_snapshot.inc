            // Standalone diagnostic build. Check early and late target-only rows.
            if (ret==0 && smart.halted && !batch.tokens[off].is_prompt) {
                static int since_stop=0;
                GGML_ASSERT(batch.view.size()==1);
                ++since_stop;
                if (since_stop==1 || since_stop==12) {
                    const char *root=getenv("LAB_VERIFY_DUMP");
                    GGML_ASSERT(root);
                    const auto flags=LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
                    std::vector<uint8_t> state(llama_state_seq_get_size_ext(ctx_tgt,0,flags));
                    GGML_ASSERT(!state.empty() &&
                        llama_state_seq_get_data_ext(ctx_tgt,state.data(),state.size(),0,flags)==state.size());
                    auto save=[&](const char *ext,const void *data,size_t bytes) {
                        const auto file=std::string(root)+"/after-"+std::to_string(since_stop)+ext;
                        auto *f=fopen(file.c_str(),"wbx");
                        if (!f || !data || fwrite(data,1,bytes,f)!=bytes || fclose(f))
                            throw std::runtime_error("snapshot failed");
                    };
                    save(".state",state.data(),state.size());
                    save(".f32",llama_get_logits_ith(ctx_tgt,0),248320*sizeof(float));
                    fprintf(stderr,"LAB_STOP_CHECK %d %d %d\n",since_stop,int(batch.tokens[off].pos[0]),
                            int(llama_memory_seq_pos_max(llama_get_memory(ctx_dft),0)));
                }
            }
