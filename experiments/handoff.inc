// An unmasked target writes one row per input. The pinned graph normally
// scatters the result to a second MTL0 allocation. For ordered rows the
// final RMSNorm scale can write directly to a view of that allocation.
extern "C" int64_t lab_handoff_offset(const int32_t *, int32_t, int32_t, int64_t);

struct lab_handoff_guard final : llm_graph_input_i {
    const int32_t capacity;
    const int64_t stride;
    int64_t offset = -1;

    lab_handoff_guard(int32_t capacity, int64_t stride) : capacity(capacity), stride(stride) {}

    int64_t plan(const llama_ubatch & batch) const {
        if (!batch.data || batch.n_seqs != 1 || batch.data->batch_idxs.size() != batch.n_tokens)
            return -1;
        return lab_handoff_offset(batch.data->batch_idxs.data(), batch.n_tokens, capacity, stride);
    }
    bool can_reuse(const llm_graph_params & params) override {
        // A later microbatch may have the same shape but a different destination.
        return offset == plan(params.ubatch);
    }
    void set_input(const llama_ubatch * batch) override {
        GGML_ASSERT(offset == plan(*batch));
        if (getenv("LAB_HANDOFF_TRACE"))
            fprintf(stderr,"LAB_DIRECT [%u,%lld,%lld]\n",batch->n_tokens,(long long)offset,
                    (long long)batch->n_tokens * stride);
    }
};
