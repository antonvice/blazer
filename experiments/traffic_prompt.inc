            // Diagnostics only, one slot. Observe every pair before rollback.
            if (ret == 0 && spec && !batch.tokens[off].is_prompt && batch.view.size() == 2)
                fprintf(stderr, "LAB_PAIR [%d,%d]\n", batch.tokens[off].token, batch.tokens[off+1].token);
            if (ret == 0 && spec && !batch.tokens[off].is_prompt && batch.view.size()==4 && getenv("LAB_V4_DUMP"))
                fprintf(stderr,"LAB_QUAD [%d,%d,%d,%d]\n",batch.tokens[off].token,batch.tokens[off+1].token,
                        batch.tokens[off+2].token,batch.tokens[off+3].token);
            // Read the target rows given to the drafter.
            if (ret == 0 && spec && batch.tokens[off].is_prompt && getenv("LAB_VERIFY_DUMP")) {
                llama_synchronize(ctx_tgt);
                const int rows = batch.view.size(), width = llama_model_n_embd_out(model_tgt);
                std::vector<float> h(size_t(rows) * width);
                if (!llama_get_embeddings_nextn_rows(ctx_tgt, 0, rows, h.data())) {
                    const float *v = llama_get_embeddings_nextn(ctx_tgt);
                    GGML_ASSERT(v);
                    memcpy(h.data(), v, h.size() * sizeof(float));
                }
                const auto path = std::string(getenv("LAB_VERIFY_DUMP")) + "/prompt.f32";
                auto *f = fopen(path.c_str(), "ab");
                if (!f || fwrite(h.data(), sizeof(float), h.size(), f) != h.size() || fclose(f))
                    throw std::runtime_error("prompt snapshot failed");
                fprintf(stderr, "LAB_HIDDEN [%d,%d]\n", rows, width);
            }
