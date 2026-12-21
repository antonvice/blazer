// M4 supports stage boundary timestamps. Only the diagnostic run splits encoders.
struct StageTimer {
    id<MTLCounterSampleBuffer> buffer;
    std::vector<string> names;
    StageTimer(){
        if(!getenv("LAB_STAGES"))return;
        auto d=[MTLCounterSampleBufferDescriptor new];
        d.sampleCount=1536;
        d.storageMode=MTLStorageModeShared;
        for(id<MTLCounterSet> set in gpu.counterSets)
            if([set.name isEqual:MTLCommonCounterSetTimestamp])d.counterSet=set;
        NSError *error=nil;
        if(!d.counterSet||![gpu supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]||
           !(buffer=[gpu newCounterSampleBufferWithDescriptor:d error:&error]))
            throw std::runtime_error("Metal stage counters unavailable");
    }
    id<MTLComputeCommandEncoder> next(id<MTLCommandBuffer> cmd,const char *name){
        auto pass=[MTLComputePassDescriptor computePassDescriptor];
        auto a=pass.sampleBufferAttachments[0];
        a.sampleBuffer=buffer;
        a.startOfEncoderSampleIndex=2*names.size();
        a.endOfEncoderSampleIndex=2*names.size()+1;
        names.emplace_back(name);
        return [cmd computeCommandEncoderWithDescriptor:pass];
    }
    void report(int pos,int count){
        auto data=[buffer resolveCounterRange:NSMakeRange(0,2*names.size())];
        if(data.length!=names.size()*16)throw std::runtime_error("missing GPU timestamps");
        auto ticks=(const uint64_t*)data.bytes;
        std::map<string,double> ms;
        for(int i=0;i<names.size();i++){
            auto a=ticks[2*i],b=ticks[2*i+1];
            if(!a||b<a||b==UINT64_MAX)throw std::runtime_error("invalid GPU timestamps");
            ms[names[i]]+=(b-a)*1e-6;
        }
        std::cerr<<Json{{"pos",pos},{"count",count},{"dispatches",names.size()},{"ms",ms}}.dump()<<'\n';
        names.clear();
    }
};
