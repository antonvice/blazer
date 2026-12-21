// Reference-path checks and kernel timings. Reuse the exact worker dispatch.
#define LAB_REPLAY
#include "worker.mm"
#include <random>

static double compare(Buffer ref, Buffer got, int n, double tolerance){
    double diff=0,total=0;
    int changed=0;
    float largest=0;
    for(int i=0;i<n;i++){
        float a=ptr(ref)[i],d=ptr(got)[i]-a;
        changed+=d!=0;
        diff+=double(d)*d;
        total+=double(a)*a;
        largest=std::max(largest,fabsf(d));
    }
    double error=sqrt(diff/total);
    std::cout<<Json{{"values",n},{"changed",changed},{"max_abs",largest},{"relative_l2",error}}.dump()<<std::endl;
    if(!(error<=tolerance))throw std::runtime_error("reference mismatch");
    return error;
}

int main()try{
    @autoreleasepool{
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)throw std::runtime_error("Metal required");
        setenv("LAB_MLX",".cache/bench001/mlx4",1);
        lean=direct=true;
        Tape tape(".cache/bench001/mlx4/model.safetensors");
        Run r(tape);
        if(r.control)throw std::runtime_error("unset LAB_LONG_CONTROL");
        std::mt19937 rng(43);
        auto fill=[&](Buffer b){
            for(size_t j=0;j<b.length/4;j++)ptr(b)[j]=bf((int(rng()%2048)-1024)/1024.f);
        };
        auto timed=[&](auto f){
            r.beginGPU();f();r.finishGPU();
            return 1000*(r.cmd.GPUEndTime-r.cmd.GPUStartTime);
        };
        auto &l=r.layers[3];
        auto old=alloc(maxContext*8192),kv=alloc(maxContext*4096),ref=alloc(B*18432*4);
        // Deterministic nonzero history. Place each dim in the independent
        // time-major reference and the blocked BF16 layout.
        auto dest=(uint16_t*)kv.contents;
        for(int t=0;t<maxContext;t++)for(int h=0;h<4;h++)for(int d=0;d<256;d++){
            int a=t*2048+h*256+d,b=(t/32*4+h)*16384;
            auto value=[&](int j,int k){
                float v=bf((int(rng()%2048)-1024)/1024.f);
                ptr(old)[a+j]=v;dest[b+k]=std::bit_cast<uint32_t>(v)>>16;
            };
            value(0,d*32+t%32);value(1024,8192+(t%32)*256+d);
        }
        r.scores=alloc(size_t(B)*16*maxContext*4);
        fill(r.temp);
        for(auto [pos,count]:std::vector<std::pair<int,int>>{{0,1},{1,2},{3,7},{31,8},{63,33},{1023,65},{2029,128},{65502,35},{65535,2},{66559,1}}){
            r.pos=pos;r.count=count;
            auto prepare=[&](bool base){
                r.bind(base?"prepare":"appendKV",{r.temp,l.a,l.b,r.query,base?old:kv});
                r.arg(5,pos);r.launch(640*count);
            };
            auto a=timed([&]{
                prepare(true);
                r.bind("attention",{r.temp,r.query,old,ref});r.arg(4,pos);r.launch(512*count);
            });
            auto b=timed([&]{prepare(false);r.attendBatch(kv);});
            std::cout<<Json{{"attention",count},{"position",pos},{"scalar_ms",a},{"new_ms",b}}.dump()<<std::endl;
            compare(ref,r.mix,count*4096,.005);
        }
        r.pipes["wide"]=pipeline(@".cache/affine-long/wide.metallib");
        r.count=B;
        fill(r.mix);
        for(auto matrix:{&l.up,&l.down,&l.in,&r.mtp->eh,&r.mtp->block.in}){
            auto &m=*matrix;
            auto prior=[&]{
                if(m.levels){
                    r.bind("draft",{m.levels,r.mix,ref},true,2);r.arg(3,m.k);r.arg(4,m.n);
                    r.launch(m.n*8,64,B);
                }else{
                    r.bind("shared",{m.tape,m.scales,m.biases,r.mix,ref},true);
                    r.arg(5,m.k);r.arg(6,m.n);r.arg(7,B);r.launch(m.n*2,128,B/32);
                }
            };
            auto test=[&]{
                if(m.levels)return r.linear(m,r.mix,r.temp);
                r.bind("wide",{m.tape,m.scales,m.biases,r.mix,r.temp},true);
                r.arg(5,m.k);r.arg(6,m.n);r.arg(7,B);r.launch(m.n,128,B/32);
            };
            timed(prior);timed(test);
            std::cout<<Json{{"matrix",m.levels?"draft":"q4"},{"k",m.k},{"n",m.n}}.dump()<<std::endl;
            compare(ref,r.temp,B*m.n,m.levels?.005:0);
            std::vector<double> base,candidate;
            for(int i=0;i<8;i++){
                if(i%2)candidate.push_back(timed(test));
                base.push_back(timed(prior));
                if(!(i%2))candidate.push_back(timed(test));
            }
            std::cout<<Json{{"old_ms",base},{"new_ms",candidate}}.dump()<<std::endl;
        }
    }
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
