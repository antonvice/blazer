// Diagnose state arithmetic independently from embeddings and quantization.
#import <Metal/Metal.h>
#include <cstdio>
#include <random>
#include <initializer_list>
using Buf=id<MTLBuffer>;
int main() {@autoreleasepool{
    auto gpu=MTLCreateSystemDefaultDevice();
    auto queue=[gpu newCommandQueue];
    auto cmd=[queue commandBuffer];
    auto enc=[cmd computeCommandEncoder];
    std::mt19937 rng(43);
    auto alloc=[&](int n){
        auto b=[gpu newBufferWithLength:4*n options:MTLResourceStorageModeShared];
        for(int i=0;i<n;i++)((float*)b.contents)[i]=int(rng()%1024-512)/512.f;
        return b;
    };
    auto copy=[&](Buf b){return [gpu newBufferWithBytes:b.contents length:b.length options:MTLResourceStorageModeShared];};
    auto bind=[&](NSString *name,std::initializer_list<Buf> buffers){
        NSString *file=name?@"state":@"delta2";
        NSString *path=[NSString stringWithFormat:@".cache/affine-smart/%@.metallib",file];
        auto lib=[gpu newLibraryWithURL:[NSURL fileURLWithPath:path] error:nullptr];
        auto pipeline=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:name?:lib.functionNames.firstObject] error:nullptr];
        if(!pipeline)abort();
        [enc setComputePipelineState:pipeline];
        int i=0;
        for(auto b:buffers){
            if(name)[enc setBuffer:b offset:0 atIndex:i++];
            else{
                auto addr=b.gpuAddress;
                [enc useResource:b usage:MTLResourceUsageRead|MTLResourceUsageWrite];
                [enc setBytes:&addr length:8 atIndex:i++];
            }
        }
    };
    auto run=[&](int n,int width=128){
        [enc dispatchThreads:MTLSizeMake(n,1,1) threadsPerThreadgroup:MTLSizeMake(width,1,1)];
    };
    auto p=alloc(24704),x=copy(p),h=alloc(8192*4),a=copy(h),b=copy(h),w=alloc(8192*4);
    auto state=alloc(524288),s=copy(state),z=copy(s),y=alloc(8192),t=alloc(8192);
    auto logA=alloc(32),bias=alloc(32),norm=alloc(128);
    int one=1,zero=0;
    for(int j=0;j<2;j++){
        bind(@"conv",{p,w,h});[enc setBufferOffset:j*12352*4 atIndex:0];
        [enc setBytes:&one length:4 atIndex:3];run(8192);
        bind(@"delta",{p,logA,bias,norm,state,y});[enc setBufferOffset:j*12352*4 atIndex:0];
        [enc setBufferOffset:j*4096*4 atIndex:5];[enc setBytes:&one length:4 atIndex:6];
        [enc setBytes:&zero length:4 atIndex:7];run(32*512,512);
    }
    bind(@"conv2",{x,w,a,b});run(8192);
    bind(@"coefficients",{x,logA,bias});run(1024);
    bind(nil,{x,s,z,t});run(4096*32);
    bind(@"gate2",{x,norm,t});run(8192);
    [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
    if(cmd.error){fprintf(stderr,"%s\n",cmd.error.localizedDescription.UTF8String);return 2;}
    auto diff=[](Buf a,Buf b){
        int n=0;
        for(int i=0;i<a.length/4;i++)n+=((float*)a.contents)[i]!=((float*)b.contents)[i];
        return n;
    };
    int cv=diff(h,b),st=diff(state,z),out=diff(y,t);
    printf("conv %d state %d output %d mismatches\n",cv,st,out);
    return cv||st||out;
}}
