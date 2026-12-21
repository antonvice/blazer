// Load one Mojo function per library. The command buffers
// use unretained references, so the pipeline lives for the process lifetime.
static bool lab_bind_air_outputs(ggml_metal_encoder_t enc, const struct ggml_metal_buffer_id *buffers,
                                int count, int outputs, NSString *path, int slot) {
    enum { max_pipelines = 15 };
    static id<MTLComputePipelineState> pipelines[max_pipelines];
    static dispatch_once_t once[max_pipelines];
    if (slot < 0 || slot >= max_pipelines) return false;
    id<MTLDevice> device = enc->obj.device;
    dispatch_once(&once[slot], ^{
        @autoreleasepool {
            NSError *error = nil;
            id<MTLComputePipelineState> pipeline = nil;
            NSURL *url = [NSURL fileURLWithPath:path];
            id<MTLLibrary> lib = [device newLibraryWithURL:url error:&error];
            if (lib.functionNames.count == 1) {
                NSString *name = lib.functionNames.firstObject;
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (fn) pipeline = [device newComputePipelineStateWithFunction:fn error:&error];
                [fn release];
            }
            [lib release];
            if (!pipeline || pipeline.threadExecutionWidth != 32 || pipeline.maxTotalThreadsPerThreadgroup < 128) {
                fprintf(stderr, "LAB_AIR unavailable %s\n", error ? error.localizedDescription.UTF8String : "unsupported pipeline");
                [pipeline release];
                pipeline = nil;
            }
            pipelines[slot] = pipeline;
        }
    });
    id<MTLComputePipelineState> pipeline = pipelines[slot];
    if (!pipeline || pipeline.device != device) return false;
    // Mojo 1.2 AIR loads a device pointer from each argument slot. Bind
    // the address including the ggml view offset and declare indirect use.
    if (@available(macOS 13.0, *)) {
        [enc->obj setComputePipelineState:pipeline];
        for (int i = 0; i < count; ++i) {
            id<MTLBuffer> buf = (id<MTLBuffer>)buffers[i].metal;
            uint64_t address = buf.gpuAddress + buffers[i].offs;
            [enc->obj useResource:buf usage:i >= count-outputs ? MTLResourceUsageWrite : MTLResourceUsageRead];
            [enc->obj setBytes:&address length:sizeof(address) atIndex:i];
        }
        return true;
    }
    return false;
}
static inline bool lab_bind_air(ggml_metal_encoder_t enc, const struct ggml_metal_buffer_id *buffers,
                                int count, NSString *path, int slot) {
    return lab_bind_air_outputs(enc, buffers, count, 1, path, slot);
}
#ifdef LAB_AIR_LIBRARY
bool lab_bind_verify(ggml_metal_encoder_t enc, const struct ggml_metal_buffer_id *buffers);
bool lab_bind_verify(ggml_metal_encoder_t enc, const struct ggml_metal_buffer_id *buffers) {
    return lab_bind_air(enc, buffers, 4, LAB_AIR_LIBRARY, 0);
}
#endif
