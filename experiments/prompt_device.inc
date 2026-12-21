bool lab_prompt_bind(ggml_metal_encoder_t, const struct ggml_metal_buffer_id *, int, int, int);
bool lab_prompt_expand(ggml_metal_encoder_t, struct ggml_metal_buffer_id *, size_t, const char *);

bool lab_prompt_bind(ggml_metal_encoder_t enc, const struct ggml_metal_buffer_id *buffers,
                     int count, int outputs, int slot) {
    static NSString *const paths[] = { LAB_PROMPT_LIBRARIES };
    if (slot<0 || slot>=(int)(sizeof(paths)/sizeof(paths[0]))) return false;
    for (int i=0;i<count;i++) {
        if (!buffers[i].metal || buffers[i].offs%4) return false;
    }
    return lab_bind_air_outputs(enc,buffers,count,outputs,paths[slot],slot);
}

// Only for the process-local, one-model, serial benchmark. Hold the source
// buffer too, so its identity cannot be recycled while a copy is cached.
bool lab_prompt_expand(ggml_metal_encoder_t enc, struct ggml_metal_buffer_id *weight,
                       size_t elements, const char *name) {
    static struct {
        id<MTLBuffer> src, dst;
        size_t offset;
    } entries[64];
    static int used=0;
    id<MTLBuffer> src=(id<MTLBuffer>)weight->metal;
    if (!src || src.device!=enc->obj.device || weight->offs%16) return false;
    @synchronized(@"qwen-prompt-cache") {
        for (int i=0;i<used;++i) {
            if (entries[i].src==src && entries[i].offset==weight->offs) {
                weight->metal=entries[i].dst;
                weight->offs=0;
                return true;
            }
        }
        if (used>=64) return false;
        id<MTLBuffer> dst=[src.device newBufferWithLength:elements*2 options:MTLResourceStorageModePrivate];
        if (!dst) return false;
        const struct ggml_metal_buffer_id args[]={*weight,{dst,0}};
        if (!lab_prompt_bind(enc,args,2,1,5)) {
            [dst release];
            return false;
        }
        ggml_metal_encoder_dispatch_threadgroups(enc,(int)(elements/(32*128)),1,1,128,1,1);
        ggml_metal_encoder_memory_barrier(enc);
        entries[used].src=[src retain];
        entries[used].offset=weight->offs;
        entries[used++].dst=dst;
        fprintf(stderr,"LAB_PREPARE %s %zu\n",name,elements*2);
        weight->metal=dst;
        weight->offs=0;
        return true;
    }
}
