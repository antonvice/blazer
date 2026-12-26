// M4 prefill attention with the real worker ABI, no model weights or tokenizer.
#define LAB_LEAN
#define LAB_REPLAY
#include "worker.mm"
#include <random>

static std::ifstream local(string name){
    std::ifstream f;
    f.exceptions(std::ios::badbit|std::ios::failbit);
    f.open(".cache/affine-share/"+name+".bin",std::ios::binary);
    return f;
}

static void readCache(Buffer kv){
    auto f=local("kv");
    std::vector<uint16_t> tile(32*2048);
    auto dst=(uint16_t*)kv.contents;
    for(int b=0;b<65536/32;b++){
        f.read((char*)tile.data(),tile.size()*2);
        for(int t=0;t<32;t++)for(int h=0;h<4;h++)for(int d=0;d<256;d++){
            int src=t*2048+h*256+d,base=(b*4+h)*16384;
            dst[base+d*32+t]=tile[src];
            dst[base+8192+t*256+d]=tile[src+1024];
        }
    }
}

static double error(Buffer x,Buffer y,int m){
    double diff=0,total=0;
    for(int i=0;i<m*4096;i++){
        double a=ptr(x)[i],d=ptr(y)[i]-a;
        diff+=d*d;total+=a*a;
    }
    double rel=sqrt(diff/total);
    if(!std::isfinite(rel))throw std::runtime_error("non-finite attention");
    return rel;
}

static void grouped(Run &r,Buffer kv,int parts){
    if(r.count%16)throw std::runtime_error("expected full groups of 16");
    for(int t=0;t<r.count;t+=16){
        int pos=r.pos+t,n=(pos+16+31)&~31;
        if(256*(n+256*parts)*4>r.scores.length)throw std::runtime_error("insufficient scratch");
        r.bind("groupedQ",{r.query,kv,r.scores},true,2);
        r.arg(3,n);r.arg(4,t);r.arg(5,parts);
        [r.enc dispatchThreads:MTLSizeMake(n,2,4) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        r.bind("causal",{r.scores});r.arg(1,n);r.arg(2,pos);r.launch(16*16*256,256);
        // Each V partition writes past the final probability, disjoint from the reads.
        r.bind("groupedV",{r.scores,kv,r.scores},true,2);
        r.arg(3,n);r.arg(4,t);r.arg(5,parts);
        [r.enc dispatchThreads:MTLSizeMake(256,2,4*parts) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        r.bind("groupedSum",{r.scores,r.mix},true,1);
        r.arg(2,n);r.arg(3,t);r.arg(4,parts);r.launch(16384);
    }
}

int main(int argc,char **argv)try{@autoreleasepool{
    gpu=MTLCreateSystemDefaultDevice();
    if(!gpu)throw std::runtime_error("Metal required");
    lean=direct=true;
    Run r;
    std::vector<string> names={"nativeStrip"};
    for(int i=1;i<argc;i++)names.emplace_back(argv[i]);
    if(argc==1)names.insert(names.end(),{"shareV","shareKV","shareEight"});
    auto load=[&](const string &op){
        r.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-flash/%s.metallib",op.c_str()]);
    };
    bool matrix=false,worker=false;
    for(auto &op:names){
        if(op.starts_with("group"))matrix=true;
        else if(op=="worker"||op=="compact"||op=="adaptive")worker=true;
        else load(op);
    }
    if(worker){
        load("finishGate");
        for(auto op:{"scores","values"})
            r.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-long/%s.metallib",op]);
        r.pipes["causal"]=pipeline(@".cache/affine-long/long.metallib",@"causal");
    }
    if(matrix){
        for(auto name:{"groupedQ","groupedV","groupedSum"})load(name);
        r.pipes["causal"]=pipeline(@".cache/affine-long/long.metallib",@"causal");
    }
    load("finish");
    r.pipes["gateAttention"]=pipeline(@".cache/affine-long/long.metallib",@"gateAttention");
    auto kv=alloc(maxContext*4096),ref=alloc(B*4096*4);
    r.scores=alloc((matrix||worker)?128<<20:32*B*16*260*4);
    bool doc=getenv("LAB_DOC");
    auto mlx=alloc(B*4096*4);
    if(doc)readCache(kv);
    else{
        std::mt19937 rng(571);
        auto sample=[&]{return bf((int(rng()%4096)-2048)/1024.f);};
        for(auto b:{r.query,r.temp})for(size_t i=0;i<b.length/4;i++)ptr(b)[i]=sample();
        for(size_t i=0;i<kv.length/2;i++)((uint16_t*)kv.contents)[i]=std::bit_cast<uint32_t>(sample())>>16;
    }
    Buffer packed=nil;
    auto permute=[&](const char *op,int start,int blocks){
        r.beginGPU();
        r.bind(op,{packed},true,-1,0);r.arg(1,start);r.launch(blocks*8*256,256);
        r.finishGPU();
        return (r.cmd.GPUEndTime-r.cmd.GPUStartTime)*1000;
    };
    for(auto &name:names)if(name.starts_with("vec")&&!packed){
        load("packCache");load("unpackCache");
        packed=alloc(kv.length);memcpy(packed.contents,kv.contents,kv.length);
        double pack=permute("packCache",0,maxContext/32);
        double unpack=permute("unpackCache",0,maxContext/32);
        if(memcmp(packed.contents,kv.contents,kv.length))throw std::runtime_error("cache round trip");
        permute("packCache",0,512);
        permute("packCache",512,maxContext/32-512);
        std::cerr<<Json{{"cache_bytes",kv.length},{"pack_ms",pack},{"unpack_ms",unpack}}.dump()<<std::endl;
    }
    auto time=[&](const string &op,int parts){
        bool old=!op.starts_with("share");
        int threads=op=="shareEight"?256:(op=="twinStrip"||op=="vecTwin")?64:128;
        r.beginGPU();
        if(op=="worker"||op=="compact"||op=="adaptive"){
            r.compact=op!="worker";
            r.adaptiveParts=op=="adaptive";
            r.attendBatch(kv);
            r.finishGPU();
            return (r.cmd.GPUEndTime-r.cmd.GPUStartTime)*1000;
        }
        if(op.starts_with("group"))grouped(r,kv,std::stoi(op.substr(5)));
        else{
            r.bind(op.c_str(),{r.query,op.starts_with("vec")?packed:kv,r.scores},true,2);
            r.arg(3,r.pos);r.arg(4,r.count);r.arg(5,parts);
            [r.enc dispatchThreads:MTLSizeMake(threads*(old?(r.count+7)/8:(r.count+31)/32),old?4:16,parts)
               threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
            r.bind("finish",{r.scores,r.mix},true,1);
            r.arg(2,r.count*16);r.arg(3,parts);r.launch(r.count*512);
        }
        r.bind("gateAttention",{r.temp,r.mix});r.launch(r.count*4096);
        r.finishGPU();
        return (r.cmd.GPUEndTime-r.cmd.GPUStartTime)*1000;
    };
    std::vector<std::pair<int,int>> cases={{0,8},{33,31},{8064,128},{16384,9},{32640,128},{65502,35},{65408,128},{66525,35}};
    if(matrix)cases={{0,16},{1921,32},{8064,128},{32640,128},{65408,128},{66544,16}};
    if(doc){
        cases.clear();
        for(int n:{8192,16384,32768,49152,65536})cases.emplace_back(n-B,B);
        if(getenv("LAB_REVERSE"))std::reverse(cases.begin(),cases.end());
    }
    for(auto [pos,m]:cases)@autoreleasepool{
        if(doc){
            string n=std::to_string(pos+m);
            local("mlx"+n).read((char*)mlx.contents,B*4096*4);
            std::vector<uint16_t> pair(B*8192);
            local("q"+n).read((char*)pair.data(),pair.size()*2);
            for(int i=0;i<B*4096;i++){
                ptr(r.query)[i]=Affine::scalar(pair[i]);
                ptr(r.temp)[i/4096*10240+6144+i%4096]=Affine::scalar(pair[B*4096+i]);
            }
        }
        int parts=pos<1024?1:32;
        r.pos=pos;r.count=m;
        Json row={{"position",pos},{"q",m},{"parts",parts}};
        for(auto &op:names){
            time(op,parts);
            if(op=="nativeStrip")memcpy(ref.contents,r.mix.contents,m*4096*4);
            double rel=error(ref,r.mix,m);
            if(doc){
                row["mlx_l2"][op]=error(mlx,r.mix,m);
                auto path=".cache/affine-share/"+op+std::to_string(pos+m)+".bin";
                if(!std::ofstream(path,std::ios::binary).write((char*)r.mix.contents,m*4096*4))
                    throw std::runtime_error("cannot save attention");
            }
            if(!(rel<=.005))throw std::runtime_error(op+" at "+std::to_string(pos)+" relative error "+std::to_string(rel));
            row["relative_l2"][op]=rel;
        }
        auto order=names;
        if(m==128)for(int i=0;i<int(names.size())*2;i++){
            for(auto &op:order){
                auto start=Clock::now();
                double gpuMs=time(op,parts);
                if(doc)row["wall_ms"][op].push_back(Ms(Clock::now()-start).count());
                row["ms"][op].push_back(gpuMs);
            }
            std::rotate(order.begin(),order.begin()+1,order.end());
            if(i+1==int(names.size()))std::reverse(order.begin(),order.end());
        }
        std::cout<<row.dump()<<std::endl;
    }
}}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
