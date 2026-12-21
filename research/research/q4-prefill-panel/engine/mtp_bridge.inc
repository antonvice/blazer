auto mtp_node = [&](int op, ggml_tensor *x) {
    ggml_tensor *result;
    switch (op) {
        case 0:
            result = build_norm(x, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
            cb(result, "mtp_hnorm", il);
            return result;
        case 1:
            result = build_norm(x, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
            cb(result, "mtp_enorm", il);
            return result;
        case 2:
            cb(x, "mtp_concat", il);
            return build_lora_mm(layer.nextn.eh_proj, x);
        default: GGML_ABORT("unknown Mojo MTP node");
    }
};
lab_node_builder builder{&mtp_node, [](void *opaque, int op, ggml_tensor *x, ggml_tensor *) {
    return (*static_cast<decltype(mtp_node) *>(opaque))(op, x);
}};
cur = lab_mtp_projection(&builder, ctx0, tok_embd, h_embd);
