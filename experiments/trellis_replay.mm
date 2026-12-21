// Replay one attention dispatch on captured inputs. No model load or generation.
#import <Metal/Metal.h>
#include <cstdio>
#include <vector>
#include <string>
using namespace std;
int main(int argc,char **argv){@autoreleasepool{
    auto dev=MTLCreateSystemDefaultDevice();
    if(!dev||argc<2)return 1;
    auto queue=[dev newCommandQueue];
    for(int i=1;i<argc;i++)@autoreleasepool{
        NSError *err=nil;
        auto lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[i])] error:&err];
        auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"attention"] error:&err];
        if(!p){fprintf(stderr,"%s\n",err.localizedDescription.UTF8String);return 2;}
        for(auto name:{"deep","sphere"}){
            string root=".cache/uzu/next/",src=root+"verify-"+name+"/3-";
            auto data=[](string path){
                auto d=[NSData dataWithContentsOfFile:@(path.c_str())];
                if(!d.length)abort();
                return d;
            };
            auto ref=data(root+(string(name)=="deep"?"uzu":"uzu-sphere")+"/112-AttentionVector-output");
            auto cmd=[queue commandBuffer];
            auto e=[cmd computeCommandEncoder];
            [e setComputePipelineState:p];
            int j=0;
            for(auto key:{"in","query","kv"}){
                auto d=data(src+key);
                [e setBuffer:[dev newBufferWithBytes:d.bytes length:d.length options:0] offset:0 atIndex:j++];
            }
            auto out=[dev newBufferWithLength:ref.length*2 options:0];
            [e setBuffer:out offset:0 atIndex:3];
            int pos=0;
            [e setBytes:&pos length:4 atIndex:4];
            [e dispatchThreads:MTLSizeMake(ref.length/16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
            if(cmd.error)return 3;
            int bad=0,first=-1;
            for(int k=0;k<ref.length/2;k++)if((((unsigned*)out.contents)[k]>>16)!=((uint16_t*)ref.bytes)[k]){
                if(!bad)first=k;
                bad++;
            }
            printf("%s %s %d %d\n",argv[i],name,bad,first);
        }
    }
}}
