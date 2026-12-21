// Replay all QTIP matrices with one deterministic INT8 input, changing only row reuse.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "trellis.h"
#include <iostream>
#include <map>
using Buffer = id<MTLBuffer>;
using Pipe = id<MTLComputePipelineState>;
struct Projection {
    Buffer codes, scales;
    uint k, n, offset;
    float book[5];
    Pipe pipe[3];
};
int main() try { @autoreleasepool {
    auto device = MTLCreateSystemDefaultDevice();
    auto queue = [device newCommandQueue];
    NSError *error = nil;
    auto check = [&] { if(error) throw std::runtime_error(error.localizedDescription.UTF8String); };
    id<MTLLibrary> lib[3];
    for(int i=0; i<3; ++i) {
        auto file = [NSString stringWithFormat:@".cache/uzu-contrib/%d.metallib",2<<i];
        lib[i] = [device newLibraryWithURL:[NSURL fileURLWithPath:file] error:&error];
        check();
    }
    auto alloc = [&](size_t bytes) {
        auto b = [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if(!b) throw std::runtime_error("Metal allocation failed");
        return b;
    };
    Tape t(".cache/uzu/split/model.safetensors");
    std::vector<Projection> mats;
    std::map<std::array<uint,4>,Pipe> pipes;
    uint rows=0;
    for(auto &[key,v] : t.header.items()) {
        if(!key.ends_with(".quantized.codes")) continue;
        string prefix = key.substr(0,key.size()-6);
        uint k = key.find("down_projection")!=string::npos ? 9216 : key.find("out_proj")!=string::npos ? 4096 : 2560;
        uint n = v.at("shape")[0];
        Format f(t.spec(prefix),k);
        if(n%16) throw std::runtime_error("expected full tiles");
        size_t size = size_t(f.stride)*n;
        Projection p{alloc(size+8),alloc(n*4),k,n,rows,{f.scale}};
        memcpy(p.codes.contents,t.get<uint8_t>(key,size),size);
        memcpy(p.scales.contents,t.get<float>(prefix+".scales",n),4*n);
        for(int j=0;j<4;j++) p.book[1+j]=f.offsets[j];
        for(uint i=0;i<3;i++) {
            std::array<uint,4> spec{uint(f.width),uint(f.bits),uint(f.restart),i};
            auto &pipe = pipes[spec];
            if(!pipe) {
                auto values = [MTLFunctionConstantValues new];
                for(int j=0;j<3;j++) [values setConstantValue:&spec[j] type:MTLDataTypeUInt atIndex:j];
                auto fn = [lib[i] newFunctionWithName:@"decode" constantValues:values error:&error];
                check();
                pipe = [device newComputePipelineStateWithFunction:fn error:&error];
                check();
            }
            p.pipe[i]=pipe;
        }
        rows+=n;
        mats.push_back(p);
    }
    if(mats.size()!=129) throw std::runtime_error("wrong checkpoint");
    auto x=alloc(9216);
    for(int i=0;i<9216;i++) ((int8_t*)x.contents)[i]=(i*73+i/127)%255-127;
    Buffer result[3]={alloc(rows*2),alloc(rows*2),alloc(rows*2)};
    const float scale=0.0137f, unused[2]={};
    const uint one=1;
    const int order[6][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
    for(int pass=0;pass<26;pass++) {
        double times[3];
        for(int i:order[pass%6]) @autoreleasepool {
            memset(result[i].contents,0x55*(i+1),rows*2);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setBuffer:x offset:0 atIndex:0];
            [enc setBytes:&scale length:4 atIndex:2];
            [enc setBytes:unused length:8 atIndex:9];
            [enc setBytes:&one length:4 atIndex:10];
            for(auto &p:mats) {
                float sums[4]={};
                for(uint c=0;c<p.k;c++) sums[c%4]+=((int8_t*)x.contents)[c];
                [enc setComputePipelineState:p.pipe[i]];
                [enc setBytes:sums length:16 atIndex:1];
                [enc setBuffer:p.codes offset:0 atIndex:3];
                [enc setBuffer:p.scales offset:0 atIndex:4];
                [enc setBytes:p.book length:20 atIndex:5];
                [enc setBuffer:result[i] offset:2*p.offset atIndex:6];
                [enc setBytes:&p.k length:4 atIndex:7];
                [enc setBytes:&p.n length:4 atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(p.n/16,1,1) threadsPerThreadgroup:MTLSizeMake(32,8>>i,1)];
            }
            [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
            error=cmd.error; check();
            times[i]=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
            if(!(times[i]>0)) throw std::runtime_error("missing GPU timestamp");
        }
        for(int i:{0,2})
            if(memcmp(result[i].contents,result[1].contents,2*rows)) throw std::runtime_error("output mismatch");
        if(pass>=2) std::cout<<Json{{"pass",pass-2},{"rows",rows},{"two_ms",times[0]},
            {"four_ms",times[1]},{"eight_ms",times[2]}}.dump()<<'\n';
    }
} } catch(const std::exception &e){ std::cerr<<e.what()<<'\n'; return 1; }
