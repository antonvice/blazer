// Replay the same Uzu QKVG input and cache rather than propagating previous layer error.
#import <Metal/Metal.h>
#include "trellis.h"
#include <filesystem>
#include <iostream>

using Buffer=id<MTLBuffer>;
namespace fs=std::filesystem;
struct Head{int8_t codes[256];float scale;};
static_assert(sizeof(Head)==260);
float fp(uint16_t x){return std::bit_cast<float>(unsigned(x)<<16);}
using Frame=std::map<string,fs::path>;
std::vector<Frame> frames(const char *dir){
    std::map<int,fs::path> files;
    for(auto &f:fs::directory_iterator(dir)){
        string s=f.path().filename();
        if(s.find("-Attention")!=string::npos)files[std::stoi(s)]=f.path();
    }
    std::vector<Frame> a;
    for(auto &[_,p]:files){
        string s=p.filename(),key=s.substr(s.rfind('-')+1);
        if(key=="qkvg")a.emplace_back();
        if(a.empty()||a.back().contains(key))throw std::runtime_error(s);
        a.back()[key]=p;
    }
    if(a.empty()||a.size()%8)throw std::runtime_error("expected eight attention layers per step");
    return a;
}
template<class T> std::vector<T> read(const Frame &f,string key,size_t n){
    auto p=f.at(key);
    std::vector<T> data(n);
    if(fs::file_size(p)!=n*sizeof(T)||!std::ifstream(p,std::ios::binary).read((char*)data.data(),n*sizeof(T)))
        throw std::runtime_error(p.string()+" size "+std::to_string(fs::file_size(p)));
    return data;
}
int main(int argc,char **argv)try{@autoreleasepool{
    if(argc!=3)return 1;
    auto dev=MTLCreateSystemDefaultDevice();
    auto queue=[dev newCommandQueue];
    auto lib=[dev newLibraryWithURL:[NSURL fileURLWithPath:@(argv[1])] error:nil];
    auto pipe=[&](NSString *name){
        auto p=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:name] error:nil];
        if(!p)throw std::runtime_error("missing Metal pipeline");
        return p;
    };
    auto prep=pipe(@"prepare"),attn=pipe(@"attention"),split=pipe(@"splitAttention"),matrix=pipe(@"matrixAttention");
    auto buf=[&](int n){return [dev newBufferWithLength:n options:MTLResourceStorageModeShared];};
    Tape model(".cache/uzu/split/model.safetensors");
    auto a=frames(argv[2]);
    int pos=0,prefix=0;
    for(int i=0;i<a.size();i++)@autoreleasepool{
        auto &f=a[i];
        int layer=i%8*4+3,n=fs::file_size(f.at("q_codes"))/4096;
        int step=std::stoi(f.at("qkvg").filename())/100000;
        if(!i)prefix=n;
        if(step)pos=prefix+step-1;
        int capacity=fs::file_size(f.at("k_codes"))/1024;
        if(n<1||pos+n>capacity||capacity>1024)throw std::runtime_error("trace length");
        auto p=buf(4*n*10240),wq=buf(1024),wk=buf(1024);
        auto q=buf(sizeof(Head)*n*16),kv=buf(sizeof(Head)*capacity*8),out=buf(4*n*4096);
        auto x=read<uint16_t>(f,"qkvg",n*10240);
        for(int j=0;j<n*10240;j++)((float*)p.contents)[j]=fp(x[j]);
        string base="decoder.transformer.layers."+std::to_string(layer)+".mixer.body.";
        memcpy(wq.contents,model.get<float>(base+"query_norm.scales",256),1024);
        memcpy(wk.contents,model.get<float>(base+"key_norm.scales",256),1024);
        auto dispatch=[&](id<MTLComputePipelineState> fn,std::initializer_list<Buffer> args,int threads,int group=128,int first=0){
            auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
            [e setComputePipelineState:fn];int j=0;
            for(auto b:args){
                size_t stride=b==p?40960:b==q?16*sizeof(Head):b==out?16384:0;
                [e setBuffer:b offset:first*stride atIndex:j++];
            }
            int offset=pos+first,count=std::min(32,n-first);
            [e setBytes:&offset length:4 atIndex:j];
            if(fn==prep)[e setBytes:ropeFrequencies.data() length:sizeof(ropeFrequencies) atIndex:6];
            if(fn==matrix)[e setBytes:&count length:4 atIndex:j+1];
            [e dispatchThreads:MTLSizeMake(threads,1,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
            [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
            if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        };
        for(int t=0;t<n;t+=32)dispatch(prep,{p,wq,wk,q,kv},std::min(32,n-t)*20*32,128,t);
        Json r={{"layer",layer},{"position",pos},{"tokens",n},{"path",f.contains("o")?(n==1?"split":"matrix"):"direct"}};
        // Compare newly prepared rows, then supply exact reference inputs for the dot products.
        for(string name:{"q","k","v"}){
            bool query=name=="q";
            int heads=query?16:4,rows=query?n*16:capacity*4,bad=0,sc=0;
            auto codes=read<uint8_t>(f,name+"_codes",rows*256);
            auto scales=read<uint16_t>(f,name+"_scales",rows);
            for(int t=0;t<(query?n:pos+n);t++)for(int h=0;h<heads;h++){
                int off=query?h*n+t:(t/32*4+h)*32+t%32;
                Head &dst=query?((Head*)q.contents)[t*16+h]:((Head*)kv.contents)[t*8+h+(name=="v"?4:0)];
                float scale=fp(scales[off]);
                if(query||t>=pos)sc+=scale!=dst.scale;
                dst.scale=scale;
                for(int c=0;c<256;c++){
                    int8_t v=int8_t(codes[off*256+c]^(name=="v"?128:0));
                    if((query||t>=pos)&&v!=dst.codes[c]){
                        if(!bad)r[name+"_first"]={t,h,c,int(dst.codes[c]),int(v)};
                        bad++;
                    }
                    dst.codes[c]=v;
                }
            }
            r[name+"_codes"]=bad;r[name+"_scales"]=sc;
        }
        bool combine=f.contains("o")&&n==1&&pos>=32;
        int group=combine?32*std::min(20,pos/32+1):128;
        if(n>32){
            for(int t=0;t<n;t+=32)dispatch(matrix,{p,q,kv,out},((std::min(32,n-t)+7)/8)*512,32,t);
        }
        else dispatch(combine?split:attn,{p,q,kv,out},combine?16*group:n*512,group);
        auto ref=read<uint16_t>(f,f.contains("o")?"o":"output",n*4096);
        int bad=0,first=-1;
        for(int j=0;j<n*4096;j++)if(((float*)out.contents)[j]!=fp(ref[j])){
            if(!bad)first=j;
            bad++;
        }
        r["attention"]=bad;r["first"]=first;
        std::cout<<r.dump()<<std::endl;
        if(i%8==7)pos+=n;
    }
}}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 2;}
