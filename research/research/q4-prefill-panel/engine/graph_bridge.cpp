#include "graph_bridge.h"

extern "C" ggml_tensor *lab_build_node(lab_node_builder *b, int32_t op, ggml_tensor *x, ggml_tensor *y) {
    return b->apply(b->context, op, x, y);
}
