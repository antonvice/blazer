// Compare one decode update at a time, supplying the actual preceding Uzu state.
#import <Metal/Metal.h>
#include "trellis.h"
#include <iostream>
#include <filesystem>
namespace fs=std::filesystem;
using Buffer=id<MTLBuffer>;
int main(int argc,char **argv)try{@autoreleasepool{
    auto gpu=MTLCreateSystemDefaultDevice();
    auto queue=[gpu newCommandQueue];
    Tape t(".cache/uzu/split/model.safetensors");
    auto buf=[&](size_t n,const void *data=nullptr){
        auto b=[gpu newBufferWithLength:n options:MTLResourceStorageModeShared];
        if(data)memcpy(b.contents,data,n);return b;
    };
    struct Test {Buffer x,w,b,norm,start,state,y;NSData *reference,*after;};
    std::vector<Test> tests;
    for(string task:{"guitar","sphere","circuit","facts","travel","ethics"}){
        std::map<int,fs::path> files;
        for(auto &e:fs::directory_iterator(".cache/uzu/force/"+task)){
            string s=e.path().filename();
            if(isdigit(s[0]))files[std::stoi(s)]=e.path();
        }
        std::vector<NSData*> before;
        int idx=0;
        auto get=[&](int i,int size){
            auto a=[NSData dataWithContentsOfFile:@(files.at(i).c_str())];
            if(a.length!=size)throw std::runtime_error(files.at(i).string());
            return a;
        };
        for(auto &[i,path]:files){
            string s=path.filename();
            if(s.ends_with("Prefill-state"))before.push_back(get(i,2097152));
            if(!s.ends_with("ConvUpdate-in_out"))continue;
            auto input=(const uint16_t*)get(i,24704).bytes;
            Test a;
            a.x=buf(12352*4);
            for(int j=0;j<12352;j++)((float*)a.x.contents)[j]=std::bit_cast<float>(unsigned(input[j])<<16);
            string p="decoder.transformer.layers."+std::to_string(idx+idx/3)+".mixer.body.";
            auto vec=[&](string name,int n){return buf(n*4,t.get<float>(p+name,n));};
            a.w=vec("a_log",32);a.b=vec("dt_bias",32);a.norm=vec("norm.scales",128);
            a.start=buf(2097152,before.at(idx).bytes);a.state=buf(2097152);a.y=buf(16384);
            a.reference=get(i+3,8192);a.after=get(i+2,2097152);
            tests.push_back(a);
            if(++idx==24)break;
        }
        if(idx!=24)return 2;
    }
    for(int arg=1;arg<argc;arg++)@autoreleasepool{
        auto lib=[gpu newLibraryWithURL:[NSURL fileURLWithPath:@(argv[arg])] error:nil];
        auto pipe=[gpu newComputePipelineStateWithFunction:[lib newFunctionWithName:@"delta"] error:nil];
        if(!pipe)return 3;
        auto cb=[queue commandBuffer];auto enc=[cb computeCommandEncoder];
        [enc setComputePipelineState:pipe];
        for(auto &a:tests){
            memcpy(a.state.contents,a.start.contents,2097152);
            int j=0,n=1,p=0;
            for(auto b:{a.x,a.w,a.b,a.norm,a.state,a.y})[enc setBuffer:b offset:0 atIndex:j++];
            [enc setBytes:&n length:4 atIndex:6];[enc setBytes:&p length:4 atIndex:7];
            [enc dispatchThreads:MTLSizeMake(512*32,1,1) threadsPerThreadgroup:MTLSizeMake(512,1,1)];
        }
        [enc endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.error)return 4;
        int state=0,bad=0;
        for(auto &a:tests){
            state+=memcmp(a.state.contents,a.after.bytes,2097152)!=0;
            for(int j=0;j<4096;j++)bad+=(((unsigned*)a.y.contents)[j]>>16)!=((const uint16_t*)a.reference.bytes)[j];
        }
        std::cout<<fs::path(argv[arg]).stem().string()<<" "<<state<<" "<<bad<<std::endl;
    }
}}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
