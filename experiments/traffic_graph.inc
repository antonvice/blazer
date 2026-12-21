    // Matrix footprint, once per graph node. This is not a DRAM counter.
    int rows = 0, count = 0, vocab = 0;
    size_t weights = 0, ffn = 0, head = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const struct ggml_tensor * op = ggml_graph_node(gf, i);
        if (op->op != GGML_OP_MUL_MAT || !ggml_is_quantized(op->src[0]->type)) continue;
        if (ggml_is_empty(op) || !(op->flags & GGML_TENSOR_FLAG_COMPUTE)) continue;
        const struct ggml_tensor * w = op->src[0];
        const size_t bytes = ggml_nbytes(w);
        ++count;
        if (op->src[1]->ne[1] > rows) rows = (int) op->src[1]->ne[1];
        weights += bytes;
        if (strstr(w->name, "ffn_")) ffn += bytes;
        if (w->ne[0] == 2560 && w->ne[1] >= 32768) {
            head += bytes;
            vocab = (int) w->ne[1];
        }
    }
    if (count) fprintf(stderr, "LAB_GRAPH [%d,%d,%zu,%zu,%zu,%d]\n", rows, count, weights, ffn, head, vocab);
