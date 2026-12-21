// Repeat a single Qwen FFN prompt projection for an Instruments counter trace.
#import <Metal/Metal.h>
#include "trellis.h"
#include <chrono>
#include <iostream>
int main(int argc,char **argv) {
    if(argc<2||chdir(argv[1]))return 2;
    @autoreleasepool{
        auto dev=MTLCreateSystemDefaultDevice();
        if(!dev)return 3;
        Json sets;
        for(id<MTLCounterSet> set in dev.counterSets)
            for(id<MTLCounter> c in set.counters)sets[set.name.UTF8String].push_back(c.name.UTF8String);
        std::cout<<sets.dump()<<std::endl;
        auto q=[dev newCommandQueue];
        auto lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:@".cache/uzu/air/state.metallib"] error:nil];
        auto fn=[lib newFunctionWithName:@"prefill"];
        auto pipe=[dev newComputePipelineStateWithFunction:fn error:nil];
        if(!pipe)return 4;
        constexpr int n=18432,k=2560,t=16;
        auto buf=[&](size_t bytes){return [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];};
        id<MTLBuffer> b[]={buf(n*k),buf(t*k),buf(n*4),buf(t*8),buf(t*n*4)};
        Tape tape(".cache/uzu/split/model.safetensors");
        string name="decoder.transformer.layers.0.mlp.body.up_projection.weights";
        Format f(tape.spec(name).at("quantization_spec"),k);
        auto codes=tape.get<uint8_t>(name+".quantized.codes",n*f.stride);
        for(int i=0;i<n;i++)f.unpack(codes+i*f.stride,(int8_t*)b[0].contents+i*k);
        for(int j=0;j<t*k;j++)((int8_t*)b[1].contents)[j]=(j*73+j/127)%255-127;
        memcpy(b[2].contents,tape.get<float>(name+".quantized.scales",n),n*4);
        std::fill_n((float*)b[3].contents,t*2,1.f);
        using clock=std::chrono::steady_clock;
        auto capture=[MTLCaptureManager sharedCaptureManager];
        if(argc==3){
            auto desc=[MTLCaptureDescriptor new];
            desc.captureObject=q;desc.destination=MTLCaptureDestinationGPUTraceDocument;
            desc.outputURL=[NSURL fileURLWithPath:[NSString stringWithUTF8String:argv[2]]];
            NSError *error=nil;
            if(![capture startCaptureWithDescriptor:desc error:&error]){
                std::cerr<<error.localizedDescription.UTF8String<<std::endl;return 6;
            }
        }
        auto start=clock::now();
        double elapsed=0;
        int steps=0;
        do @autoreleasepool{
            auto cmd=[q commandBuffer];
            auto e=[cmd computeCommandEncoder];
            [e setComputePipelineState:pipe];
            for(int i=0;i<5;i++)[e setBuffer:b[i] offset:0 atIndex:i];
            [e setBytes:&k length:4 atIndex:5];[e setBytes:&f.scale length:4 atIndex:6];
            [e setBytes:&n length:4 atIndex:7];[e setBytes:&t length:4 atIndex:8];
            for(int j=0;j<8;j++)[e dispatchThreads:MTLSizeMake(n*4,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
            if(cmd.error)return 5;
            if(argc==3){[capture stopCapture];return 0;}
            elapsed+=cmd.GPUEndTime-cmd.GPUStartTime;steps+=8;
        }while(clock::now()-start<std::chrono::seconds(2));
        std::cout<<Json{{"steps",steps},{"gpu_s",elapsed},{"logical_weight_gbs",double(steps)*n*k/elapsed/1e9}}.dump()<<std::endl;
    }
}
