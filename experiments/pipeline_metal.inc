// Only the server's single-slot decode thread opens this two-step window.
// The scalar buffer is separate from llama_context's reusable output array.
static _Thread_local struct {
    int stage;
    ggml_metal_t owner;
    id<MTLBuffer> token;
    id<MTLCommandBuffer> ready;
} feedback;

#define LAB_API __attribute__((visibility("default")))
LAB_API void lab_begin_pair(void);
LAB_API int lab_device_token_pending(void);
LAB_API int lab_end_pair(int *);
LAB_API void lab_begin_pair(void) {
    GGML_ASSERT(feedback.stage == 0);
    feedback.stage = 1;
}

LAB_API int lab_device_token_pending(void) {
    return feedback.stage == 2;
}

LAB_API int lab_end_pair(int * early) {
    int result = -1;
    if (feedback.ready) {
        // Checked after llama_process for the next position returned.
        *early = feedback.ready.status < MTLCommandBufferStatusCompleted;
        [feedback.ready waitUntilCompleted];
        if (feedback.stage == 3 && feedback.ready.status == MTLCommandBufferStatusCompleted) {
            result = *(const int32_t *) feedback.token.contents;
        }
        [feedback.ready release];
        [feedback.token release];
    }
    memset(&feedback, 0, sizeof(feedback));
    return result;
}

static bool lab_token_input(ggml_metal_t ctx, const struct ggml_tensor * t, size_t offset, size_t size) {
    if (feedback.stage != 2 || ctx != feedback.owner) return false;
    if (offset || size != sizeof(int32_t) || t->type != GGML_TYPE_I32 || strcmp(t->name,"MTL0#inp_tokens#0")) return false;
    feedback.stage = 3;
    return true;
}
