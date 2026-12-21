    // A masked, zero-output batch of the one-block draft model only
    // advances its cache. Preserve the backend's scaled/rotated KV paths.
    const auto *cache = inp_attn->mctx;
    if (!params.n_outputs && cparams.embeddings_nextn_masked && !cparams.training &&
        !cparams.embeddings && !cparams.embeddings_nextn_dev && lab_mojo_graph() &&
        !inp_attn->self_k_rot[il] && !inp_attn->self_v_rot[il] &&
        !cache->get_k_scale(il) && !cache->get_v_scale(il)) {
        auto node = [&](int op, ggml_tensor *x) -> ggml_tensor * {
            switch (op) {
                case 0: return build_norm(x, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
                case 1: return build_rope(x, inp_pos, il);
                case 2: return cache->cpy_k(ctx0, x, inp_attn->get_k_idxs(), il);
                case 3: return cache->cpy_v(ctx0, x, inp_attn->get_v_idxs(), il);
                default: GGML_ABORT("unknown cache operation");
            }
        };
        lab_node_builder builder{&node, [](void *p, int op, ggml_tensor *x, ggml_tensor *) {
            return (*static_cast<decltype(node) *>(p))(op, x);
        }};
        lab_mtp_catchup(&builder, gf, ctx0, Kcur, Vcur, n_embd_head, n_head_kv, n_tokens);
        fprintf(stderr, "LAB_CATCHUP rows=%d\n", int(n_tokens));
        return;
    }
    ggml_tensor * inp_out_ids = build_inp_out_ids();
