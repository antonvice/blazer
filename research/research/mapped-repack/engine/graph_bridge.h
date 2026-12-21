#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
struct ggml_tensor;
struct ggml_context;
struct lab_node_builder {
    void *context;
    ggml_tensor *(*apply)(void *, int, ggml_tensor *, ggml_tensor *);
};
extern "C" ggml_tensor *lab_qwen_block(lab_node_builder *, ggml_tensor *, int32_t, int32_t);
extern "C" ggml_tensor *lab_build_node(lab_node_builder *, int32_t, ggml_tensor *, ggml_tensor *);
extern "C" ggml_tensor *lab_dense_swiglu(lab_node_builder *, ggml_context *, ggml_tensor *);
static bool lab_mojo_graph() {
    static const bool enabled = [] {
        const char *v = std::getenv("LAB_VARIANT");
        return !v || std::strcmp(v, "stock") != 0;
    }();
    return enabled;
}
extern "C" ggml_tensor *lab_mtp_projection(lab_node_builder *, ggml_context *, ggml_tensor *, ggml_tensor *);
extern "C" ggml_tensor *lab_silu_gate(ggml_context *, ggml_tensor *, ggml_tensor *);
