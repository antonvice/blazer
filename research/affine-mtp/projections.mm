// Isolate weight reuse. Both paths issue 129 dispatches for two input rows.
// No proposal, recurrent update, sampling or host wait inside the GPU timer.
#define LAB_REPLAY
#include "worker.mm"
int main()try{
    @autoreleasepool{
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)throw std::runtime_error("Metal required");
        setenv("LAB_MLX",".cache/bench001/mlx4",1);
        lean=direct=true;
        Tape tape(".cache/bench001/mlx4/model.safetensors");
        Run r(tape);
        r.count=2;
        auto input=alloc(2*9216*4);
        for(int i=0;i<2*9216;i++)ptr(input)[i]=bf(((i*43+i/11+17)%251-125)/64.f);
        struct Pair {Matrix *m;Buffer output[2];};
        std::vector<Pair> all;
        auto add=[&](Matrix &m){all.push_back({&m,{alloc(m.n*8),alloc(m.n*8)}});};
        for(auto &l:r.layers){add(l.in);add(l.out);add(l.up);add(l.down);}
        add(r.head);
        for(int pass=-1;pass<16;pass++)@autoreleasepool{
            Json row={{"pass",pass},{"dispatches",all.size()}};
            for(int j=0;j<2;j++){
                r.verifying=j^(pass>0&&pass%2);
                r.beginGPU();
                for(auto &op:all)r.linear(*op.m,input,op.output[r.verifying]);
                r.finishGPU();
                row[r.verifying?"fused_ms":"separate_ms"]=1000*(r.cmd.GPUEndTime-r.cmd.GPUStartTime);
            }
            if(pass<0){
                size_t n=0;
                for(auto &op:all){
                    auto p=op.output[0],q=op.output[1];
                    if(memcmp(p.contents,q.contents,p.length))throw std::runtime_error("projection mismatch");
                    n+=p.length/4;
                }
                row["checked"]=n;
            }
            std::cout<<row.dump()<<std::endl;
        }
    }
}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
