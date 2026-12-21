// Keep the backend's quantization policy, scaled weights and optional LoRA
// adapters for each linear map. Mojo owns how the three maps compose.
auto project = [&](int stage, ggml_tensor *input) -> ggml_tensor * {
    if (stage == 0) {
        auto *value = build_lora_mm(up, input);
        cb(value, "ffn_up", il);
        return value;
    }
    if (stage == 1) {
        auto *value = build_lora_mm(gate, input);
        cb(value, "ffn_gate", il);
        return value;
    }
    GGML_ASSERT(stage == 2);
    cb(input, "ffn_swiglu", il);
    return build_lora_mm(down, input);
};
lab_node_builder builder{&project, [](void *opaque, int op, ggml_tensor *x, ggml_tensor *) {
    return (*static_cast<decltype(project) *>(opaque))(op, x);
}};
static const bool traced = [] {
    if (std::getenv("LAB_TRACE")) std::fprintf(stderr, "lab graph: dense_swiglu\n");
    return true;
}();
(void)traced;
return lab_dense_swiglu(&builder, ctx0, cur);
