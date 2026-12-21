// Screen the actual 32 layers, with the old unfused path as the bitwise reference.
#define LAB_REPLAY
#include "control.mm"
int main() try {
    @autoreleasepool {
        gpu=MTLCreateSystemDefaultDevice();
        if(!gpu)throw std::runtime_error("Metal required");
        setenv("LAB_MLX",".cache/bench001/mlx4",1);
        Tape tape(".cache/bench001/mlx4/model.safetensors");
        lean=direct=fusedCLI=true;
        Run run(tape);
        run.count=run.pos=1;run.plan=0;
        auto input=alloc(9216*4);
        for(int i=0;i<9216;i++)ptr(input)[i]=bf(((i*43+i/11+17)%251-125)/64.f);
        for(string role:{"up","down","in","out","head"})@autoreleasepool{
            bool gate=role=="up",add=role=="down"||role=="out";
            int count=role=="head"?1:32;
            auto matrix=[&](int i)->Matrix&{
                auto &l=run.layers[i];
                return gate?l.up:role=="in"?l.in:role=="out"?l.out:role=="down"?l.down:run.head;
            };
            auto output=[&](int i){return alloc(4*matrix(i).n/(gate?2:1));};
            std::array<Buffer,32> ref,buf;
            size_t bytes=0;
            for(int i=0;i<count;i++){
                ref[i]=output(i);buf[i]=output(i);
                auto &m=matrix(i);bytes+=m.tape.length+m.scales.length+m.biases.length;
            }
            std::vector<string> arms{"a"};
            for(char alg:string("qh"))for(char r:string("248")){
                string op={alg,gate?'g':add?'r':'p',r};
                if(!run.pipes.count(op))run.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-decode/%s.metallib",op.c_str()]);
                arms.push_back(op);
            }
            for(int pass=-1;pass<14;pass++){
                for(auto &op:arms)@autoreleasepool{
                    auto& dest=pass<0&&op=="a"?ref:buf;
                    if(add)for(int i=0;i<count;i++)memcpy(dest[i].contents,input.contents,K*4);
                    run.cmd=[run.queue commandBuffer];run.enc=[run.cmd computeCommandEncoder];
                    for(int i=0;i<count;i++){
                        auto &m=matrix(i);
                        auto y=dest[i];
                        if(op=="a"){
                            run.linear(m,input,gate?run.temp:add?run.proj:y);
                            if(gate){run.bind("swiglu",{run.temp,y});run.launch(9216);}
                            if(add){run.bind("residual",{y,run.proj});run.launch(K);}
                        }else{
                            run.bind(op.c_str(),{m.tape,m.scales,m.biases,input,y,run.lut},true,4,add?4:-1);
                            run.arg(6,m.k);run.launch(m.n*32/(op.back()-'0'),64);
                        }
                    }
                    [run.enc endEncoding];[run.cmd commit];[run.cmd waitUntilCompleted];
                    if(run.cmd.error)throw std::runtime_error(run.cmd.error.localizedDescription.UTF8String);
                    auto ms=1000*(run.cmd.GPUEndTime-run.cmd.GPUStartTime);
                    int bad=0,n=0;
                    if(pass<0)for(int i=0;i<count;i++){
                        for(int j=0;j<dest[i].length/4;j++){
                            auto a=ptr(ref[i])[j],b=ptr(dest[i])[j];
                            bad+=!std::isfinite(b)||a!=b;n++;
                        }
                    }
                    std::cout<<Json{{"role",role},{"op",op},{"pass",pass},{"bytes",bytes},{"ms",ms},{"checked",n},{"bad",bad}}.dump()<<std::endl;
                }
                if(pass>=0)std::rotate(arms.begin(),arms.begin()+1,arms.end());
                if(pass==6)std::reverse(arms.begin(),arms.end());
            }
        }
    }
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
