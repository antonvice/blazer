// Experimental Metal 4 dispatch for the synchronous packed worker.
static id<MTLResidencySet> resident;
struct Metal4 {
    id<MTL4CommandQueue> queue;
    id<MTL4CommandAllocator> allocator;
    id<MTL4CommandBuffer> cmd;
    id<MTL4ComputeCommandEncoder> enc;
    id<MTL4ArgumentTable> args;
    Buffer constants;
    size_t cursor;
    Metal4(){
        if(!getenv("LAB_METAL4"))return;
        if(!lean||getenv("LAB_STAGES")||getenv("LAB_TRACE_DIR")||getenv("LAB_STEP_TIMES"))
            throw std::runtime_error("Metal 4 needs packed inference without profiling");
        NSError *error=nil;
        auto d=[MTL4ArgumentTableDescriptor new];
        d.maxBufferBindCount=12;
        args=[gpu newArgumentTableWithDescriptor:d error:&error];
        allocator=[gpu newCommandAllocator];
        cmd=[gpu newCommandBuffer];
        queue=[gpu newMTL4CommandQueue];
        resident=[gpu newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:&error];
        constants=[gpu newBufferWithLength:1<<19 options:MTLResourceStorageModeShared];
        if(!queue||!allocator||!cmd||!args||!resident||!constants)
            throw std::runtime_error(error.localizedDescription.UTF8String?:"Metal 4 unavailable");
        [resident addAllocation:constants];
        [queue addResidencySet:resident];
    }
    void begin(){
        [allocator reset];
        [cmd beginCommandBufferWithAllocator:allocator];
        enc=[cmd computeCommandEncoder];
        if(!enc)throw std::runtime_error("Metal 4 encoder unavailable");
        [enc setArgumentTable:args];
        cursor=0;
    }
    template<class T> void arg(int i,const T &value){
        if(cursor+sizeof(T)>constants.length)throw std::runtime_error("constant buffer full");
        memcpy((char*)constants.contents+cursor,&value,sizeof(T));
        [args setAddress:constants.gpuAddress+cursor atIndex:i];
        cursor+=(sizeof(T)+15)&~size_t(15);
    }
    void launch(MTLSize grid,MTLSize block){
        [enc dispatchThreads:grid threadsPerThreadgroup:block];
        [enc barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch
                     visibilityOptions:MTL4VisibilityOptionDevice];
    }
    double finish(){
        [enc endEncoding];enc=nil;
        [cmd endCommandBuffer];[resident commit];
        auto done=dispatch_semaphore_create(0);
        auto options=[MTL4CommitOptions new];
        __block id<MTL4CommitFeedback> feedback;
        [options addFeedbackHandler:^(id<MTL4CommitFeedback> f){
            feedback=f;
            dispatch_semaphore_signal(done);
        }];
        id<MTL4CommandBuffer> list[]={cmd};
        [queue commit:list count:1 options:options];
        dispatch_semaphore_wait(done,DISPATCH_TIME_FOREVER);
        if(feedback.error)throw std::runtime_error(feedback.error.localizedDescription.UTF8String);
        return 1000*(feedback.GPUEndTime-feedback.GPUStartTime);
    }
};
