// Same kernel and packed layout as the end-to-end worker, without graph or tokenization.
#define LAB_REPLAY
#include "worker.mm"
int main(int argc,char **argv)try{
    if(argc!=2)return 2;
    @autoreleasepool{
        gpu=MTLCreateSystemDefaultDevice();
        auto queue=[gpu newCommandQueue];
        int bits=std::stoi(argv[1]);
        auto kernel=pipeline([NSString stringWithFormat:@".cache/affine/a%d.metallib",bits]);
        string root=".cache/affine/";
        Tape t((".cache/bench001/mlx"+std::to_string(bits)+"/model.safetensors").c_str());
        Affine loader{t,bits};
        for(string role:{"gate","down","head"})@autoreleasepool{
            std::vector<string> keys;
            if(role=="head")keys={"embed_tokens"};
            else for(int i=0;i<32;i++)keys.push_back("layers."+std::to_string(i)+".mlp."+role+"_proj");
            Matrix m;loader.matrix(m,role=="down"?9216:K,keys);
            auto x=alloc(m.k*4),out=alloc(m.n*4);
            for(int i=0;i<m.k;i++)ptr(x)[i]=((i*43+17)%251-125)/64.f;
            for(int repeat=-3;repeat<15;repeat++)@autoreleasepool{
                auto start=Clock::now();
                auto cmd=[queue commandBuffer];auto e=[cmd computeCommandEncoder];
                [e setComputePipelineState:kernel];
                int i=0;
                for(auto v:{m.tape,m.scales,m.biases,x,out}){
                    auto p=v.gpuAddress;
                    [e useResource:v usage:v==out?MTLResourceUsageWrite:MTLResourceUsageRead];
                    [e setBytes:&p length:8 atIndex:i++];
                }
                int zero=0;
                [e setBytes:&m.k length:4 atIndex:5];
                [e setBytes:&m.n length:4 atIndex:6];
                [e setBytes:&zero length:4 atIndex:7];
                [e dispatchThreads:MTLSizeMake(m.n*8,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)];
                [e endEncoding];[cmd commit];[cmd waitUntilCompleted];
                double ms=Ms(Clock::now()-start).count();
                if(cmd.error)throw std::runtime_error(cmd.error.localizedDescription.UTF8String);
                if(repeat>=0)std::cout<<Json{{"engine","mojo"},{"bits",bits},{"role",role},
                    {"repeat",repeat},{"ms",ms},{"gpu",1000*(cmd.GPUEndTime-cmd.GPUStartTime)}}.dump()<<'\n';
            }
            std::ofstream f(root+"mojo"+std::to_string(bits)+role,std::ios::binary);
            f.exceptions(std::ios::failbit|std::ios::badbit);
            f.write((char*)out.contents,m.n*4);
        }
    }
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
