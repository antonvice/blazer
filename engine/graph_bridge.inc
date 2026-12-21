// Called during graph construction only. Named tensors stay visible to the
// reference evaluator, and the backend keeps ownership of nodes and caches.
auto build_node = [&](int op, ggml_tensor *x, ggml_tensor *y) -> ggml_tensor * {
    ggml_tensor *out = nullptr;
    switch (op) {
        case 0:
            out = build_norm(x, model.layers[il].attn_norm, nullptr, LLM_NORM_RMS, il);
            cb(out, "attn_norm", il);
            ggml_build_forward_expand(gf, out);
            return out;
        case 1: return build_layer_attn_linear(inp->get_recr(), x, il);
        case 2: return build_layer_attn(inp->get_attn(), x, inp_pos, il);
        case 3: return ggml_get_rows(ctx0, x, inp_out_ids);
        case 4:
            out = ggml_add(ctx0, x, y);
            cb(out, "attn_residual", il);
            return out;
        case 5:
            out = build_norm(x, model.layers[il].attn_post_norm, nullptr, LLM_NORM_RMS, il);
            cb(out, "attn_post_norm", il);
            return out;
        case 6:
            out = build_layer_ffn(x, il);
            cb(out, "ffn_out", il);
            return out;
        case 7:
            out = ggml_add(ctx0, x, y);
            cb(out, model.arch == LLM_ARCH_QWEN35MOE ? "post_moe" : "post_ffn", il);
            out = build_cvec(out, il);
            cb(out, "l_out", il);
            return out;
        default: GGML_ABORT("unknown Mojo graph node");
    }
};
lab_node_builder builder{&build_node, [](void *opaque, int op, ggml_tensor *x, ggml_tensor *y) {
    return (*static_cast<decltype(build_node) *>(opaque))(op, x, y);
}};
inpL = lab_qwen_block(&builder, inpL, hparams.is_recr(il),
                      il == n_layer - 1 && crop_before_nextn(inp_out_ids));
