// Only reinterpret adjacent dense, immutable rows from one backend buffer.
// All other weight arrangements and adapter requests use the original graph.
auto *gate = model.layers[il].ffn_gate;
auto *up = model.layers[il].ffn_up;
if (cur->ne[1] == 1 && cur->ne[2] == 1 && cur->ne[3] == 1 &&
    gate && up && gate->type == GGML_TYPE_Q4_K && up->type == gate->type &&
    gate->ne[0] == 2560 && gate->ne[1] == 9216 && ggml_is_matrix(gate) &&
    ggml_are_same_shape(gate, up) && ggml_is_contiguous(gate) && ggml_is_contiguous(up) &&
    gate->buffer && gate->buffer == up->buffer && gate->data && up->data &&
    ggml_backend_buffer_get_usage(gate->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
    reinterpret_cast<uintptr_t>(up->data) == reinterpret_cast<uintptr_t>(gate->data) + ggml_nbytes(gate) &&
    loras->empty() && !get_weight_scale(gate) && !get_weight_scale(up) &&
    !get_input_scale(gate) && !get_input_scale(up)) {
    auto *joined = ggml_new_tensor_2d(ctx0, gate->type, gate->ne[0], 2 * gate->ne[1]);
    ggml_format_name(joined, "blk.%d.ffn_gate_up.weight", il);
    const auto span = ggml_nbytes(gate) + ggml_nbytes(up);
    const auto base = reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(gate->buffer));
    const auto start = reinterpret_cast<uintptr_t>(gate->data);
    const auto bytes = ggml_backend_buffer_get_size(gate->buffer);
    if (!joined->data && start >= base && bytes >= span && start - base <= bytes - span &&
        ggml_backend_buffer_get_alloc_size(gate->buffer, joined) <= span &&
        ggml_backend_tensor_alloc(gate->buffer, joined, gate->data) == GGML_STATUS_SUCCESS) {
        auto project = [&](int stage, ggml_tensor *input) -> ggml_tensor * {
            return build_lora_mm(stage == 0 ? joined : model.layers[il].ffn_down, input);
        };
        lab_node_builder builder{&project, [](void *opaque, int op, ggml_tensor *x, ggml_tensor *) {
            return (*static_cast<decltype(project) *>(opaque))(op, x);
        }};
        if (std::getenv("LAB_TRACE_JOIN")) {
            std::fprintf(stderr, "LAB_JOIN layer=%d buffer=%s\n", il, ggml_backend_buffer_name(gate->buffer));
        }
        cur = lab_joined_ffn(&builder, ctx0, cur);
        cb(cur, "ffn_out", il);
        return cur;
    }
}
