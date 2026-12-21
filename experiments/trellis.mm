// Experimental single-sequence backend for the pinned Mirai Qwen3.5-4B-S checkpoint.
#import <Metal/Metal.h>
#include "trellis.h"
#include "trellis_pack.h"
#include "llama.h"
#include "../engine/graph_bridge.h"
#include <iostream>
#include <chrono>
#include <map>
#include <array>
using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
using Clock=std::chrono::steady_clock;
using Ms=std::chrono::duration<double,std::milli>;
constexpr int K=2560,N=248320,B=64,CTX=1024;
static id<MTLDevice> gpu;
static bool lean=getenv("LAB_PACKED_PREFILL");
static bool direct;
static bool layered=getenv("LAB_LAYERED");
enum Features { Gate=1, Center=2, Adaptive=4, Residual=8, LongCenter=16 };
static constexpr int fusedPreset=Gate|Center|Adaptive;
static bool experiment=getenv("LAB_FFN");
static bool fusedCLI=false;
static bool rowCLI=false;
enum Reuse { Vocab=1, FFNUp=2, Input=4, Outputs=8 };
static constexpr int rowPreset=Vocab|FFNUp|Input|Outputs;
static const bool smeEnabled=getenv("LAB_SME")!=nullptr;
static bool kv8=lean||getenv("LAB_KV8")!=nullptr;
static size_t headBytes(){return kv8?260:256*sizeof(float);}
static Buffer alloc(size_t bytes,const void *src=nullptr){
    auto b=[gpu newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if(!b)throw std::runtime_error("Metal allocation failed");
    if(src)memcpy(b.contents,src,bytes);
    return b;
}
static Pipeline pipeline(NSString *path,NSString *name=nil);
// The one-shot path releases its compressed staging buffer before the next matrix.
struct Loader {
    const Tape &t;
    id<MTLCommandQueue> queue;
    std::map<string,Pipeline> kernels;
    bool check=getenv("LAB_UNPACK_CHECK");
    bool mojo=check||getenv("LAB_UNPACK");
    size_t verified=0;
    void expand(string op,Buffer tape,Buffer dst,int cols,int stride){
        op[0]='u';
        auto &p=kernels[op];
        if(!p)p=pipeline([NSString stringWithFormat:@".cache/uzu/air/%s.metallib",op.c_str()]);
        auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];
        [e setComputePipelineState:p];
        [e useResource:tape usage:MTLResourceUsageRead];
        [e useResource:dst usage:MTLResourceUsageWrite];
        auto src=tape.gpuAddress,out=dst.gpuAddress;
        [e setBytes:&src length:8 atIndex:0];[e setBytes:&out length:8 atIndex:1];
        [e setBytes:&cols length:4 atIndex:2];[e setBytes:&stride length:4 atIndex:3];
        [e dispatchThreads:MTLSizeMake(dst.length/16,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [e endEncoding];[cb commit];[cb waitUntilCompleted];
        if(cb.error)throw std::runtime_error(cb.error.localizedDescription.UTF8String);
    }
};
struct Matrix{
    int n,k;
    float level,offset[4];
    Buffer levels,scales,signs,mix,tape;
    string op;
    int stride;
    void load(Loader &loader,string name,int rows,int cols){@autoreleasepool{
        auto &t=loader.t;
        n=rows;k=cols;
        auto spec=t.spec(name);
        if(spec.at("incoherence_spec").at("processing_mode")!="input")throw std::runtime_error(name);
        Format f(spec.at("quantization_spec"),k);
        level=f.scale;memcpy(offset,f.offsets,sizeof offset);
        auto codes=t.get<uint8_t>(name+".quantized.codes",size_t(f.stride)*n);
        if(direct||loader.mojo){
            stride=f.stride;
            op="q"+std::to_string(f.width)+std::to_string(f.bits);
            tape=alloc(size_t(n)*stride+8); // pad the last aligned load
            memcpy(tape.contents,codes,size_t(n)*stride);
        }
        scales=alloc(4*n,t.get<float>(name+".quantized.scales",n));
        signs=alloc(4*k,t.get<int>(name+".incoherence_signs.signs",k));
        int d=k/(k&-k);
        mix=alloc(4*d*d,t.get<float>(name+".incoherence_signs.orthogonal_factor",d*d));
        if(lean)return;
        levels=alloc(size_t(n)*k);
        if(loader.mojo){
            loader.expand(op,tape,levels,k,stride);
            if(!direct)tape=nil;
            if(!loader.check)return;
        }
        std::vector<int8_t> ref(loader.check?levels.length:0);
        auto dst=loader.check?ref.data():(int8_t*)levels.contents;
        dispatch_apply(n/32,DISPATCH_APPLY_AUTO,^(size_t tile){
            for(size_t j=32*tile;j<32*tile+32;j++)f.unpack(codes+j*f.stride,dst+j*cols);
        });
        if(loader.check){
            if(memcmp(dst,levels.contents,levels.length))throw std::runtime_error("unpack mismatch "+name);
            loader.verified+=levels.length;
        }
    }}
};
struct Layer {
    Matrix in,out,up,down;
    Buffer pre,post,a,b,c,d,history,ssm;
    std::vector<int8_t> up16;
    bool recurrent;
    void load(Loader &loader,int i){
        auto &t=loader.t;
        string p="decoder.transformer.layers."+std::to_string(i)+".";
        auto vec=[&](string s,int n){return alloc(4*n,t.get<float>(p+s,n));};
        pre=vec("mixer.pre_norm.scales",K);post=vec("mlp.pre_norm.scales",K);
        up.load(loader,p+"mlp.body.up_projection.weights",18432,K);
        if(smeEnabled){
            up16.resize(size_t(up.n)*K);
            auto src=(const int8_t*)up.levels.contents;
            auto dst=up16.data();
            dispatch_apply(up.n/16,DISPATCH_APPLY_AUTO,^(size_t tile){
                pack16(src+tile*16*K,dst+tile*16*K,K);
            });
        }
        down.load(loader,p+"mlp.body.down_projection.weights",K,9216);
        p+="mixer.body.";
        recurrent=i%4!=3;
        in.load(loader,p+(recurrent?"in_proj":"qkvg_projection")+".weights",recurrent?12352:10240,K);
        out.load(loader,p+(recurrent?"out_proj":"out_projection")+".weights",K,4096);
        if(recurrent){
            a=vec("conv.weights",8192*4); b=vec("a_log",32); c=vec("dt_bias",32);d=vec("norm.scales",128);
            history=alloc(8192*16); ssm=alloc(32*128*128*4);
        }else{
            a=vec("query_norm.scales",256);b=vec("key_norm.scales",256);
            history=alloc(CTX*8*headBytes());
        }
    }
};
#include "trellis_cpu.inc"
static Pipeline pipeline(NSString *path,NSString *name){
    NSError *err=nil;
    auto lib=[gpu newLibraryWithURL:[NSURL fileURLWithPath:path] error:&err];
    if(lib&&!name&&lib.functionNames.count!=1)throw std::runtime_error("expected one Mojo kernel per metallib");
    auto fn=[lib newFunctionWithName:name?:lib.functionNames.firstObject];
    auto p=fn?[gpu newComputePipelineStateWithFunction:fn error:&err]:nil;
    if(!p||p.threadExecutionWidth!=32)throw std::runtime_error(err.localizedDescription.UTF8String?:"Metal function missing");
    return p;
}

#include "trellis_profile.h"
struct Run {
    StageTimer stages;
    const char *projection=nullptr;
    id<MTLCommandQueue> queue=[gpu newCommandQueue];
    id<MTLComputeCommandEncoder> enc;
    std::map<string,Pipeline> pipes;
    std::array<Layer,32> layers;
    Matrix head;
    Layer *layer;
    Buffer table,lastNorm,lut;
    const uint16_t *embeddings;
    Buffer x=alloc(B*K*4),norm=alloc(B*K*4),temp=alloc(B*18432*4),mix=alloc(B*9216*4),proj=alloc(B*K*4);
    Buffer q=alloc(B*9216),meta=alloc(B*8),query=alloc(B*16*headBytes()),logits=alloc(N*4),winner=alloc(4);
    int pos=0,count=0,rows=2,promptSize=0;
    Buffer partial;
    const bool scan=layered&&getenv("LAB_SCAN")&&[gpu.name isEqualToString:@"Apple M4"];
    const bool m4=layered&&[gpu.name isEqualToString:@"Apple M4"];
    const bool fastDecode=m4&&getenv("LAB_FAST_DECODE")&&!strcmp(getenv("LAB_FAST_DECODE"),"1");
    // Scheduling is independent of the experimental projection kernels.
    int submission()const{
        auto s=getenv("LAB_SUBMIT_AFTER");
        if(!m4||!s)return fastDecode?2:0;
        if(*s<'0'||*s>'2'||s[1])throw std::runtime_error("LAB_SUBMIT_AFTER must be 0, 1 or 2");
        return *s-'0';
    }
    const int submitAfter=submission();
    int splitSteps=0;
    double splitGap=0;
    int parts=0,width=0,capacity=B;
    // M4 sweep in research/uzu-prompt. Charge narrower tiles for extra tape reads.
    int tileWidth(int n)const{
        if(width)return width;
        if(n<=16)return 16;
        int best=64,cost=INT_MAX;
        for(int w:{64,48,32,24}){
            int padded=(n+w-1)/w*w;
            int score=padded*(w==24?115:w==32?105:100);
            if(score<cost){cost=score;best=w;}
        }
        return best;
    }
    int splitCount(int n,int cols)const{
        if(parts)return parts;
        if(cols!=K||n>64)return 1;
        if(n<=24)return 4;
        return n<=32||n>48?2:1;
    }
    void reserve(int n){
        if(layered&&prompt()){
            int splits=splitCount(n,K);
            size_t size=size_t(n)*(parts?18432:K)*splits*4;
            if(splits>1&&partial.length<size)partial=alloc(size);
        }
        if(n<=capacity)return;
        int size=(n+63)&~63;
        x=alloc(size*K*4);norm=alloc(size*K*4);proj=alloc(size*K*4);
        temp=alloc(size*18432*4);mix=alloc(size*9216*4);
        q=alloc(size*9216);meta=alloc(size*8);query=alloc(size*16*headBytes());
        capacity=size;
    }
    const int preset=fusedCLI?fusedPreset:experiment?std::stoi(getenv("LAB_FFN")):0;
    int plan=preset;
    const int rowMode=rowCLI?rowPreset:getenv("LAB_ROW_REUSE")?std::stoi(getenv("LAB_ROW_REUSE")):0;
    int reuse=rowMode;
    void validateRows()const{
        if(reuse<0||reuse>15||(reuse&&(!lean||plan!=fusedPreset)))
            throw std::runtime_error("invalid row reuse");
    }
    bool skipAdd()const{return (plan&Residual)&&count==1&&!prompt();}
    bool fuse()const{return (plan&Gate)&&count==1&&!prompt();}
    bool useSME=false;
    int smeCalls=0,cpuRows=0;
    struct Span{double start,end;id<MTLCommandBuffer> projection;};
    std::array<Span,32> spans{};
    uint64_t fence=0;
    id<MTLSharedEvent> ready,finished;
    MTLSharedEventListener *listener;
    double smeMs=0;
    std::vector<int8_t> packed;
    std::vector<int> tile;
    double gpuMs=0;
    const char *trace=getenv("LAB_TRACE_DIR");
    bool profile=getenv("LAB_STEP_TIMES");
    id<MTLCommandBuffer> cmd;
    int tracePos=getenv("LAB_TRACE_POS")?std::stoi(getenv("LAB_TRACE_POS")):0;
    int traceLayer=getenv("LAB_TRACE_LAYER")?std::stoi(getenv("LAB_TRACE_LAYER")):-1;
    bool tracing()const{
        return trace&&pos==tracePos&&(traceLayer==-2|| (traceLayer<0?layer<&layers[4]:layer==&layers.at(traceLayer)));
    }
    void sample(const char *name,Buffer buf,int bytes){
        if(!tracing())return;
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        auto index=layer-layers.data();
        auto prefix=index?std::to_string(index)+"-":"";
        std::ofstream f(string(trace)+"/"+prefix+name,std::ios::binary);
        f.exceptions(std::ios::badbit|std::ios::failbit);
        f.write((char*)buf.contents,bytes);
        cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];
    }
    Run(const Tape &t,bool unpack=false){
        if(layered&&(!lean||!rowMode))throw std::runtime_error("layered prefill needs row reuse");
        if(plan<0||plan>31)throw std::runtime_error("invalid FFN plan");
        validateRows();
        if(plan&&!lean)throw std::runtime_error("FFN experiments require packed prefill");
        if(stages.buffer&&(smeEnabled||trace||getenv("LAB_QTIP_CHECK")))throw std::runtime_error("profile GPU inference alone");
        if(lean&&(smeEnabled||getenv("LAB_QTIP_CHECK")||getenv("LAB_UNPACK_CHECK")))
            throw std::runtime_error("packed prefill requires GPU-only projections");
        if(smeEnabled){
            if(!hasSME())throw std::runtime_error("SME with 512-bit streaming vectors required");
            ready=[gpu newSharedEvent];finished=[gpu newSharedEvent];
            listener=[[MTLSharedEventListener alloc] initWithDispatchQueue:
                dispatch_queue_create("lab.sme",dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL,QOS_CLASS_USER_INITIATED,0))];
            if(!ready||!finished||!listener)throw std::runtime_error("Metal shared events unavailable");
            packed.resize(16*K);tile.resize(16*18432);
        }
        const char *path=lean?".cache/uzu/air/packed.metallib":".cache/uzu/air/state.metallib";
        NSString *state=[NSString stringWithUTF8String:getenv("LAB_STATE")?:path];
        for(NSString *op in @[@"lookup",@"rotateQ",@"rms",@"residual",@"swiglu",@"prefill",@"splitK",@"combine",@"conv",@"delta",@"best"])
            pipes[op.UTF8String]=pipeline(state,op);
        if(scan){
            pipes["scan"]=pipeline(@".cache/uzu/air/scan.metallib");
            for(NSString *op in @[@"coefficients",@"recurrentGate"])
                pipes[op.UTF8String]=pipeline(state,op);
        }
        for(NSString *op in @[@"prepare",@"attention"])
            pipes[op.UTF8String]=pipeline(kv8?@".cache/uzu/air/kv8.metallib":state,op);
        if(kv8)for(NSString *op in @[@"splitAttention",@"matrixAttention"])
            pipes[op.UTF8String]=pipeline(@".cache/uzu/air/kv8.metallib",op);
        if(!lean)for(NSString *op in @[@"one",@"two",@"four",@"aligned"])
            pipes[op.UTF8String]=pipeline([NSString stringWithFormat:@".cache/uzu/air/%@.metallib",op]);
        if(direct){
            const char *ops=rowMode?"vgjeacimnrowxy":lean?(experiment||fusedCLI?"vgjeacimnro":"vgje"):"qhdfblpstv";
            for(char prefix:string(ops))for(string code:{"26","46","47","48"}){
                string op=prefix+code;
                if(layered&&strchr("egjmn",prefix))op="p"+op;
                pipes[op]=pipeline([NSString stringWithFormat:@".cache/uzu/air/%s.metallib",op.c_str()]);
            }
        }
        if(fastDecode)for(string op:{"x26","x46","x47","x48","w46","w47","w48"})
            pipes[op]=pipeline([NSString stringWithFormat:@".cache/uzu/air/fast%s.metallib",op.c_str()]);
        if(lean&&(experiment||fusedCLI)){
            lut=alloc(65536*2);
            auto cb=[queue commandBuffer];auto e=[cb computeCommandEncoder];
            [e setComputePipelineState:pipeline(state,@"gateTable")];
            [e setBuffer:lut offset:0 atIndex:0];
            [e dispatchThreads:MTLSizeMake(65536,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
            [e endEncoding];[cb commit];[cb waitUntilCompleted];
            if(cb.error)throw std::runtime_error("SiLU table initialization failed");
        }else if(direct&&!lean){
            lut=alloc(4*65536);
            auto p=(int8_t*)lut.contents;
            for(int i=0;i<65536;i++)for(int j=0;j<4;j++)p[4*i+j]=int((levels(i)>>(8*j))&255)-54;
        }
        lastNorm=alloc(K*4,t.get<float>("decoder.transformer.output_norm.scales",K));
        embeddings=t.get<uint16_t>("decoder.embedding.input_embedding.weights",size_t(N)*K);
        if(!lean)table=alloc(size_t(N)*K*2,embeddings);
        Loader loader{t,queue};
        loader.mojo|=unpack;
        head.load(loader,"decoder.embedding.output_embedding",N,K);
        for(int i=0;i<32;i++)layers[i].load(loader,i);
        if(loader.check)fprintf(stderr,"Verified %zu Mojo unpack bytes against CPU\n",loader.verified);
    }
    void bind(const char *name,std::initializer_list<Buffer> buffers,bool air=false,int dst=4,int update=-1){
        if(stages.buffer){
            [enc endEncoding];
            bool projectionOp=(air&&dst==4)||!strcmp(name,"prefill")||!strcmp(name,"combine");
            enc=stages.next(cmd,projectionOp?projection:name);
        }
        [enc setComputePipelineState:pipes.at(name)];
        int i=0;
        for(auto b:buffers){
            if(air){
                auto address=b.gpuAddress;
                MTLResourceUsage usage=i==dst?MTLResourceUsageWrite:MTLResourceUsageRead;
                if(i==dst&&b==x)usage|=MTLResourceUsageRead;
                if(i==update)usage|=MTLResourceUsageWrite;
                [enc useResource:b usage:usage];
                [enc setBytes:&address length:8 atIndex:i++];
            }else [enc setBuffer:b offset:0 atIndex:i++];
        }
    }
    template<class T> void arg(int i,const T &value){[enc setBytes:&value length:sizeof(value) atIndex:i];}
    void launch(int threads,int group=128,int groupsY=1){
        [enc dispatchThreads:MTLSizeMake(threads,groupsY,1) threadsPerThreadgroup:MTLSizeMake(group,1,1)];
    }
    void linear(Matrix &m,Buffer input,Buffer output,bool final=false){
        if(stages.buffer)projection=final?"head":&m==&layer->in?"in":&m==&layer->out?"out":&m==&layer->up?"up":"down";
        int batch=final?1:count;
        bind("rotateQ",{input,m.signs,m.mix,q,meta});
        if(final)[enc setBufferOffset:(count-1)*K*4 atIndex:0];
        arg(5,m.k);arg(6,m.offset);launch(batch*512,512);
        if(!final&&tracing()){
            const char *name=&m==&layer->in?"in":&m==&layer->out?"out":&m==&layer->up?"up":"down";
            sample((string(name)+".q").c_str(),q,batch*m.k);
            sample((string(name)+".meta").c_str(),meta,batch*8);
            project(m,batch,output);
            sample(name,output,batch*m.n*4/((&m==&layer->up&&fuse())?2:1));
        }else project(m,batch,output);
    }
    // A serial SME queue owns packed and tile. The GPU writes the leading
    // rows of each token while the CPU projects the remaining rows.
    void cpuUp(Layer *block,int batch,Buffer output,int startRow){
        auto &m=block->up;
        const bool reduce=reduceScales(m.n);
        auto start=Clock::now();
        auto xq=(const int8_t*)q.contents;
        auto dst=ptr(output),scale=ptr(m.scales),aux=ptr(meta);
        for(int t=0;t<batch;t+=16){
            int n=std::min(16,batch-t);
            pack16(xq+t*K,packed.data(),K,n);
            sme_prompt(block->up16.data()+startRow*K,packed.data(),tile.data(),K,m.n-startRow);
            for(int i=startRow;i<m.n;i++)for(int j=0;j<n;j++){
                float dot=std::fma(float(tile[16*(i-startRow)+j]),m.level,aux[2*(t+j)+1]);
                float a=aux[2*(t+j)];
                dst[(t+j)*m.n+i]=reduce?(dot*a)*scale[i]:dot*(scale[i]*a);
            }
            smeCalls++;
        }
        smeMs+=Ms(Clock::now()-start).count();
    }
    void smeUp(Matrix &m,int batch,Buffer output){
        [enc endEncoding];
        if(cpuRows){
            auto block=layer;
            int cut=m.n-cpuRows;
            Span *span=profile?&spans[block-layers.data()]:nullptr;
            uint64_t ticket=++fence;
            [ready notifyListener:listener atValue:ticket block:^(id<MTLSharedEvent>,uint64_t){
                if(span)span->start=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
                cpuUp(block,batch,output,cut);
                if(span)span->end=clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9;
                finished.signaledValue=ticket;
            }];
            [cmd encodeSignalEvent:ready value:ticket];
            if(span){[cmd commit];cmd=[queue commandBuffer];span->projection=cmd;}
            enc=[cmd computeCommandEncoder];
            prefill(m,batch,output,cut);
            [enc endEncoding];
            if(span){[cmd commit];cmd=[queue commandBuffer];}
            // SwiGLU consumes both slices. Only the GPU waits for the CPU slice.
            [cmd encodeWaitForEvent:finished value:ticket];
            enc=[cmd computeCommandEncoder];
            return;
        }
        [cmd commit];[cmd waitUntilCompleted];
        if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
        gpuMs+=1000*(cmd.GPUEndTime-cmd.GPUStartTime);
        cpuUp(layer,batch,output,0);
        cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];
    }
    // Uzu 0.7.5 selects its epilogue from the full prompt, before our tiling.
    bool reduceScales(int n)const{
        int side=promptSize<=16||(promptSize-1)%64<32?32:64;
        int tiles=(promptSize+side-1)/side*((n+side-1)/side);
        return 2*tiles<=(promptSize<=16?768:384);
    }
    bool prompt()const{return pos<promptSize&&promptSize>1;}
    void prefill(Matrix &m,int batch,Buffer output,int n){
        bind("prefill",{m.levels,q,m.scales,meta,output});
        arg(5,m.k);arg(6,m.level);arg(7,m.n);arg(8,batch);arg(9,int(reduceScales(m.n)));
        launch(n*4);
    }
    void project(Matrix &m,int batch,Buffer output){
        bool air=batch==1&&(!prompt()||&m==&head);
        int reduce=reduceScales(m.n);
        if(!air&&lean){
            auto op=m.op;
            int w=layered?tileWidth(batch):batch;
            int splits=layered?splitCount(batch,m.n):std::max(parts,1);
            int groups=(batch+w-1)/w;
            bool adaptive=layered||(plan&Adaptive);
            op[0]=w<=16?'e':adaptive&&w<=24?'m':w<=32?'g':adaptive&&w<=48?'n':'j';
            if(layered)op="p"+op;
            bind(op.c_str(),{m.tape,q,m.scales,meta,splits>1?partial:output},true);
            arg(5,m.k);arg(6,m.level);arg(7,m.stride);arg(8,m.n);arg(9,batch);arg(10,reduce);arg(11,splits);
            launch(m.n*2*splits,128,groups);
            if(splits>1){
                bind("combine",{partial,m.scales,meta,output});
                arg(4,m.n);arg(5,batch);arg(6,m.level);arg(7,splits);arg(8,reduce);
                launch(batch*m.n);
            }
            return;
        }
        if(!air&&useSME && &m==&layer->up)return smeUp(m,batch,output);
        if(!air&&parts){
            bind("splitK",{m.levels,q,m.scales,meta,partial});
            arg(5,m.k);arg(6,m.level);arg(7,m.n);arg(8,batch);arg(9,parts);
            launch(m.n*4*parts);
            bind("combine",{partial,m.scales,meta,output});
            arg(4,m.n);arg(5,batch);arg(6,m.level);arg(7,parts);arg(8,reduce);
            launch(batch*m.n);return;
        }
        if(!air)return prefill(m,batch,output,m.n);
        if(rows>=5){
            auto op=m.op;
            op[0]="qhdfblpstv"[rows-5];
            if((plan&Center)&&m.k==K)op[0]='i';
            if(skipAdd()&&m.n==K)op[0]=(plan&LongCenter)?'o':'r';
            if(&m==&layer->up&&fuse())op[0]=(plan&Center)?'c':'a';
            int kind=&m==&head?Vocab:m.k!=K?Outputs:op[0]=='c'?FFNUp:Input;
            bool eight=reuse&kind;
            if(eight)op[0]=kind==Outputs?'y':kind==FFNUp?'x':'w';
            bind(op.c_str(),{m.tape,q,m.scales,meta,output},true);
            arg(5,m.k);arg(6,m.level);arg(7,m.stride);
            if(lut)[enc useResource:lut usage:MTLResourceUsageRead];
            arg(8,lut?lut.gpuAddress:m.tape.gpuAddress);
            if(eight){
                launch(m.n*4,kind==Vocab?(fastDecode?64:128):32);
                return;
            }
            launch(m.n*32/(rows<7?1:rows==7||rows==12?2:4));return;
        }
        static const char *names[]={"two","one","two","aligned","four"};
        static constexpr int tile[]={2,1,2,1,4}; // mode 0 uses CPU after prompt
        bind(names[rows],{m.levels,q,m.scales,meta,output},true);
        arg(5,m.k);arg(6,m.level);
        launch(m.n*32/tile[rows]);
    }
    // Check all Mojo paths against ARM SDOT on the same signed inputs, separately
    // from BF16 rounding, token choice, recurrent math and timing.
    void check(){
        for(int j=0;j<9216;j++)((int8_t*)q.contents)[j]=(j*73+j/127)%255-127;
        ptr(meta)[0]=1;ptr(meta)[1]=0;
        std::array<Buffer,11> results;
        for(auto &r:results)r=alloc(N*4);
        size_t matrices=0,products=0,bytes=0,packedBytes=0;
        auto test=[&](Matrix &m){
            auto cmd=[queue commandBuffer];
            enc=[cmd computeCommandEncoder];
            auto scales=m.scales;
            m.scales=alloc(m.n*4);
            std::fill_n(ptr(m.scales),m.n,1.f);
            float f=m.level;m.level=1;
            for(int b=0;b<results.size();b++){rows=b?b+4:2;project(m,1,results[b]);}
            [enc endEncoding];enc=nil;[cmd commit];[cmd waitUntilCompleted];
            if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
            auto w=(int8_t*)m.levels.contents;
            auto input=(int8_t*)q.contents;
            for(int i=0;i<m.n;i+=4){
                int exact[4];
                trellis_dot4(w+size_t(i)*m.k,input,m.k,exact);
                for(int j=0;j<4;j++){
                    if(i==0){
                        int64_t ref=0;
                        for(int z=0;z<m.k;z++)ref+=w[j*m.k+z]*input[z];
                        if(ref!=exact[j])throw std::runtime_error("SDOT");
                    }
                    for(int b=0;b<results.size();b++)if(exact[j]!=ptr(results[b])[i+j])
                        throw std::runtime_error(m.op+" row "+std::to_string(i+j)+" kernel "+std::to_string(b));
                }
            }
            m.level=f;m.scales=scales;
            products+=m.n;matrices++;bytes+=m.levels.length;packedBytes+=size_t(m.stride)*m.n;
        };
        for(auto &l:layers){test(l.in);test(l.out);test(l.up);test(l.down);}
        test(head);
        std::cout<<Json{{"kernels",{"expanded","packed","hash","hash2","hash4","center4","lookup4","pair4","stream2","stream4","half4","sdot"}},{"matrices",matrices},{"outputs",products},{"scalar",4*matrices},
            {"expanded",bytes},{"packed",packedBytes},{"ok",true}}.dump()<<std::endl;
    }
    // Fixed scratch slots implement engine/graph.mojo's node order.
    void cpuNode(int op){
        auto &l=*layer;
        auto a=ptr(x),b=ptr(norm),tmp=ptr(temp),mid=ptr(mix),v=ptr(proj);
        switch(op){
        case 0:case 5:rms(b,a,op==0?l.pre:l.post,K);break;
        case 1:case 2:
            cpuLinear(l.in,b,tmp);
            if(op==1)recurrent(l,tmp,mid);else attend(l,tmp,mid,pos);
            cpuLinear(l.out,mid,v);break;
        case 4:case 7:for(int i=0;i<K;i++)a[i]=bf(a[i]+v[i]);break;
        case 6:
            cpuLinear(l.up,b,tmp);
            for(int i=0;i<9216;i++)mid[i]=bf(tmp[i]*bf(silu(tmp[9216+i])));
            cpuLinear(l.down,mid,v);break;
        default:throw std::runtime_error("unsupported node");
        }
    }
    id<MTLCommandBuffer> blocks(){
        lab_node_builder builder{this,nullptr};
        id<MTLCommandBuffer> first=nil;
        for(auto &l:layers){
            layer=&l;
            if(trace&&(rows||count>1))sample("embedding",x,K*count*4);
            lab_qwen_block(&builder,nullptr,l.recurrent,0);
            // Let the GPU start while the CPU encodes the remaining layers.
            // Both buffers use one ordered queue. Only the last needs a host wait.
            if(submitAfter&&layer==&layers[submitAfter-1]&&rows&&count==1&&pos>=promptSize&&!trace){
                [enc endEncoding];first=cmd;[first commit];
                cmd=[queue commandBuffer];enc=[cmd computeCommandEncoder];
            }
        }
        return first;
    }
    int cpuStep(int id,bool output){
        auto src=(const uint16_t*)table.contents+size_t(id)*K;
        for(int i=0;i<K;i++)ptr(x)[i]=std::bit_cast<float>(unsigned(src[i])<<16);
        blocks();
        pos++;
        if(!output)return -1;
        rms(ptr(norm),ptr(x),lastNorm,K);
        cpuLinear(head,ptr(norm),ptr(logits));
        auto y=ptr(logits);
        return std::max_element(y,y+N)-y;
    }
    void node(int op){
        if(!rows&&count==1)return cpuNode(op);
        auto &l=*layer;
        switch(op){
        case 0:case 5:bind("rms",{x,op==0?l.pre:l.post,norm}); launch(1024*count,1024);
            sample(op==0?"pre":"post",norm,count*K*4);break;
        case 1:case 2:
            linear(l.in,norm,temp);
            if(op==1){
                bind("conv",{temp,l.a,l.history});arg(3,count);launch(8192);
                sample("conv",temp,count*12352*4);
                if(scan&&prompt()){
                    bind("coefficients",{temp,l.b,l.c});launch(count*512);
                    bind("scan",{temp,l.ssm,mix},true,2,1);arg(3,count);launch(4096*32/4);
                    bind("recurrentGate",{temp,l.d,mix});launch(4096*count);
                }else{
                    bind("delta",{temp,l.b,l.c,l.d,l.ssm,mix});arg(6,count);arg(7,int(prompt()));launch(32*512,512);
                }
                sample("delta",mix,count*4096*4);
                sample("state",l.ssm,l.ssm.length);
            }else{
                bind("prepare",{temp,l.a,l.b,query,l.history});arg(5,pos);
                if(kv8)arg(6,ropeFrequencies);
                launch(20*32*count);
                sample("query",query,count*16*headBytes());
                sample("kv",l.history,count*8*headBytes());
                if(kv8&&promptSize>32&&pos<promptSize){
                    bind("matrixAttention",{temp,query,l.history,mix});arg(4,pos);arg(5,count);
                    launch(((count+7)/8)*512,32);
                }else if(kv8&&count==1&&pos>=32){
                    int threads=32*std::min(20,pos/32+1);
                    bind("splitAttention",{temp,query,l.history,mix});arg(4,pos);launch(16*threads,threads);
                }else{
                    bind("attention",{temp,query,l.history,mix});arg(4,pos);launch(512*count);
                }
                sample("attention",mix,count*4096*4);
            }
            linear(l.out,mix,skipAdd()?x:proj);break;
        case 4:case 7:
            if(skipAdd())break;
            bind("residual",{x,proj});launch(K*count);break;
        case 6:
            if(fuse())linear(l.up,norm,mix);
            else{
                linear(l.up,norm,temp);
                bind("swiglu",{temp,mix});launch(9216*count);
            }
            sample("swiglu",mix,count*9216*4);
            linear(l.down,mix,skipAdd()?x:proj);break;
        default:throw std::runtime_error("unsupported graph node");
        }
    }
    int step(const int *ids,int n,bool output){
        @autoreleasepool{
            reserve(n);
            count=n;
            if(!rows&&count==1)return cpuStep(*ids,output);
            cmd=[queue commandBuffer];
            enc=[cmd computeCommandEncoder];
            if(lean){
                // Only touch the selected 5 KiB rows of the mapped BF16 embedding table.
                for(int i=0;i<n;i++){
                    auto row=embeddings+size_t(ids[i])*K;
                    auto dst=ptr(x)+i*K;
                    for(int j=0;j<K;j++)dst[j]=std::bit_cast<float>(unsigned(row[j])<<16);
                }
            }else{
                bind("lookup",{table,x});[enc setBytes:ids length:n*4 atIndex:2];launch(K*n);
            }
            auto first=blocks();
            if(output){
                bind("rms",{x,lastNorm,norm});launch(1024*count,1024);
                linear(head,norm,logits,true);
                bind("best",{logits,winner});launch(512,512);
            }
            [enc endEncoding];enc=nil;[cmd commit];
            auto submitted=profile?Clock::now():Clock::time_point{};
            [cmd waitUntilCompleted];
            if(first.error)throw std::runtime_error(first.error.localizedDescription.UTF8String);
            if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
            if(stages.buffer)stages.report(pos,n);
            if(profile&&cpuRows&&prompt())for(auto &s:spans){
                if(!s.projection||s.projection.error)throw std::runtime_error("invalid overlap profile");
                std::cerr<<Json{{"cpu_start",s.start},{"cpu_end",s.end},{"gpu_start",s.projection.GPUStartTime},
                    {"gpu_end",s.projection.GPUEndTime},{"cpu_rows",cpuRows},{"position",pos}}.dump()<<'\n';
                s.projection=nil;
            }
            double begin=first?first.GPUStartTime:cmd.GPUStartTime;
            double gap=first?1000*(cmd.GPUStartTime-first.GPUEndTime):0;
            if(first){splitSteps++;splitGap+=gap;}
            if(profile)std::cerr<<Json{{"tokens",n},{"position",pos},{"gpu_start",begin},
                {"gpu_end",cmd.GPUEndTime},{"wait_ms",Ms(Clock::now()-submitted).count()},
                {"split_gap_ms",gap}}.dump()<<'\n';
            gpuMs+=1000*(cmd.GPUEndTime-begin);
            pos+=n;
            return output?*(int*)winner.contents:-1;
        }
    }
};
extern "C" ggml_tensor *lab_build_node(lab_node_builder *b,int32_t op,ggml_tensor *,ggml_tensor *){
    ((Run*)b->context)->node(op);
    return nullptr;
}
#ifndef LAB_REPLAY
#include "trellis_prefix.h"
// Byte-level tokens can split a character at the generation limit.
static constexpr size_t completeBytes(std::string_view text){
    if(text.empty())return 0;
    size_t i=text.size()-1;
    while(i&&(text[i]&0xc0)==0x80)--i;
    unsigned char lead=text[i];
    size_t width=lead<0xc2||lead>0xf4?1:lead<0xe0?2:lead<0xf0?3:4;
    return text.size()-i<width?i:text.size();
}
static_assert(completeBytes("a\xC3")==1&&completeBytes("a\xE2\x82")==1&&completeBytes("a\xF0\x9F\x93")==1);
static_assert(completeBytes("é")==2&&completeBytes("€")==3&&completeBytes("🚀")==4&&completeBytes("\xEF\xBF\xBD")==3);

int main(int argc,char **argv)try{
    bool chat=argc==5&&!strcmp(argv[4],"--chat");
    if(chat||(argc==5&&!strcmp(argv[4],"--prefill")))layered=lean=fusedCLI=rowCLI=true;
    else if(argc==5&&!strcmp(argv[4],"--reuse"))lean=fusedCLI=rowCLI=true;
    else if(argc==5&&!strcmp(argv[4],"--fused")){lean=true;fusedCLI=true;}
    else if(argc==5&&!strcmp(argv[4],"--packed"))lean=true;
    else if(argc!=1&&argc!=4)throw std::runtime_error("invalid worker arguments");
    bool cli=argc!=1;
    if(cli&&chdir(argv[1]))throw std::runtime_error("cannot open project root");
    @autoreleasepool{
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)throw std::runtime_error("Metal required");
        auto loaded=Clock::now();
        llama_log_set([](ggml_log_level,const char*,void*){},nullptr);
        auto params=llama_model_default_params();
        params.vocab_only=true;
        auto model=llama_model_load_from_file(".cache/models/Qwen3.5-4B-Q4_K_M.gguf",params);
        if(!model)throw std::runtime_error("missing tokenizer");
        auto vocab=llama_model_get_vocab(model);
        Tape t(".cache/uzu/split/model.safetensors");
        // The one-shot M4 CLI uses the measured preset. Research workers select modes explicitly.
        const bool packed=cli&&[gpu.name isEqualToString:@"Apple M4"];
        kv8|=packed||lean;
        direct=packed||lean||getenv("LAB_QTIP");
        Run run(t,packed);
        if(getenv("LAB_QTIP_CHECK")&&direct){run.check();llama_model_free(model);return 0;}
        fprintf(stderr,"Ready in %.2f s, %.2f GB allocated on %s\n",Ms(Clock::now()-loaded).count()/1000,gpu.currentAllocatedSize/1e9,gpu.name.UTF8String);
        Sessions sessions;
        string transcript;
        if(chat)std::cerr<<"Enter a message, /reset or /exit. Context includes replies (1024 tokens).\n";
        for(string line;;)@autoreleasepool{
            if(!cli||chat){
                if(chat)std::cerr<<"> "<<std::flush;
                if(!std::getline(std::cin,line))break;
                if(chat&&line=="/exit")break;
                if(chat&&line=="/reset"){transcript.clear();sessions={};continue;}
                if(chat&&line.empty())continue;
            }
            try{
                auto start=Clock::now();
                Json req=cli?Json{{"user",chat?line:string(argv[2])},{"limit",std::stoi(argv[3])}}:Json::parse(line);
                // Preserve the original 16-token control for JSON experiment requests.
                int batch=req.value("batch",layered?CTX:lean?B:cli?32:16),cap=req.value("limit",32);
                run.rows=req.value("rows",packed||lean?14:2);
                if(lean){
                    run.plan=experiment?req.value("plan",run.preset):run.preset;
                    if(run.plan<0||run.plan>31)throw std::runtime_error("invalid FFN plan");
                    run.reuse=experiment&&run.rowMode?req.value("reuse",run.rowMode):run.rowMode;
                    run.validateRows();
                }
                run.useSME=req.value("sme",smeEnabled);
                if(run.useSME&&!smeEnabled)throw std::runtime_error("enable SME weight packing with LAB_SME=1");
                run.cpuRows=req.value("cpu_rows",0);
                if(run.cpuRows<0||run.cpuRows>=18432||run.cpuRows%16||(run.cpuRows&&!run.useSME))
                    throw std::runtime_error("cpu_rows requires SME and full 16-row tiles below 18432");
                run.smeCalls=0;run.smeMs=0;
                if(kv8&&!run.rows)throw std::runtime_error("INT8 attention requires GPU decode");
                run.parts=req.value("parts",0);
                if(lean&&(run.rows!=14||run.parts>8))throw std::runtime_error("packed prefill needs rows=14 and at most 8 splits");
                if(!lean&&batch>32)throw std::runtime_error("expanded prefill tile limit is 32");
                if(run.parts<0||run.parts>16||(run.parts&(run.parts-1)))throw std::runtime_error("invalid split");
                run.width=req.value("width",0);
                if(run.width&&(!layered||!(run.width==16||run.width==24||run.width==32||run.width==48||run.width==64)))
                    throw std::runtime_error("invalid tile width");
                if(!layered&&run.parts&&!run.partial)run.partial=alloc(16*B*18432*4);
                if((run.rows<0||run.rows>(direct?14:4))||batch>(layered?CTX:B)||batch<1||cap<=0||cap>=CTX)throw std::runtime_error("invalid rows, batch or limit");
                string prompt=req.contains("prompt")?req.at("prompt").get<string>():
                    transcript+"<|im_start|>user\n"+req.at("user").get<string>()+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
                int ids[CTX];
                int n=llama_tokenize(vocab,prompt.data(),prompt.size(),ids,CTX,false,true);
                if(n<=0||n+cap>CTX||std::any_of(ids,ids+n,[](int a){return a<0||a>=N;}))
                    throw std::runtime_error("empty or over 1024 tokens including output");
                string key=chat?"chat":req.value("session","");
                if(!key.empty()&&!layered)throw std::runtime_error("sessions require layered prefill");
                run.promptSize=n;run.pos=0;run.gpuMs=0;run.splitSteps=0;run.splitGap=0;
                auto cache=key.empty()?nullptr:&sessions.get(key,run,ids);
                int next=cache?cache->restore(run,ids):-1;
                int reused=run.pos;
                if(!reused)for(auto &l:run.layers)if(l.recurrent){
                    memset(l.history.contents,0,l.history.length);memset(l.ssm.contents,0,l.ssm.length);
                }
                for(int i=reused;i<n;i+=batch)next=run.step(ids+i,std::min(batch,n-i),i+batch>=n);
                if(cache&&reused<n)cache->save(run,ids,next);
                auto first=Clock::now();
                Json audit;
                if(req.value("audit",false)){
                    audit=Json::array();
                    Prefix::buffers(run,[&](Buffer b,size_t size){
                        audit.push_back(std::hash<std::string_view>{}({(char*)b.contents,size}));
                    });
                }
                std::vector<int> tokens;
                string text;
                size_t printed=0;
                while(next!=248046&&next!=248044){
                    if(next<0||next>=N)throw std::runtime_error("invalid argmax");
                    char buf[512];
                    int len=llama_token_to_piece(vocab,next,buf,sizeof buf,0,true);
                    if(len<0)throw std::runtime_error("token buffer");
                    text.append(buf,len);
                    if(chat){
                        size_t end=completeBytes(text);
                        std::cout.write(text.data()+printed,end-printed).flush();
                        printed=end;
                    }
                    tokens.push_back(next);
                    if((int)tokens.size()==cap)break;
                    next=run.step(&next,1,true);
                }
                if((int)tokens.size()==cap)text.resize(completeBytes(text));
                double ms=Ms(Clock::now()-start).count();
                Json result={{"text",text},{"tokens",tokens},{"prompt_tokens",n},{"ms",ms},
                    {"ttft_ms",Ms(first-start).count()},{"gpu_ms",run.gpuMs},{"ids",std::vector<int>(ids,ids+n)}};
                if(run.submitAfter)result["submission"]={{"after",run.submitAfter},{"steps",run.splitSteps},
                    {"gap_ms",run.splitGap},{"fast_projections",run.fastDecode}};
                if(run.useSME){result["sme_ms"]=run.smeMs;result["sme_tiles"]=run.smeCalls;}
                if(chat){
                    transcript=prompt+text+"<|im_end|>\n";
                    std::cout<<std::endl;
                    std::cerr<<n<<" input, "<<reused<<" cached, "<<int(Ms(first-start).count())<<" ms to first token\n";
                    continue;
                }
                if(layered)result["cached_tokens"]=reused;
                if(!audit.is_null())result["audit"]=audit;
                if(cli){std::cout<<text<<std::endl;break;}
                std::cout<<result.dump(-1,' ',false,Json::error_handler_t::replace)<<std::endl;
            }catch(const std::exception& e){
                if(chat){std::cerr<<e.what()<<'\n';continue;}
                if(cli)throw;
                std::cout<<Json{{"error",e.what()}}.dump()<<std::endl;
            }
        }
        llama_model_free(model);
    }
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
#endif
