#define LAB_REPLAY
#include "probe.mm"

int main()try{@autoreleasepool{
    gpu=MTLCreateSystemDefaultDevice();
    if(!gpu)throw std::runtime_error("Metal required");
    setenv("LAB_MLX",".cache/bench001/mlx4",1);
    lean=direct=true;
    Run r;
    Tape tape(".cache/bench001/mlx4/model.safetensors");
    Affine model{tape,4};
    for(int i:{0,3})model.load(r.layers[i],i);
    r.pipes["shared"]=pipeline(@".cache/affine-tile/shared4.metallib");
    auto ref=alloc(B*18432*4);
    for(int i=0;i<B*9216;i++)ptr(r.mix)[i]=bf(((i*37+i/13)%199-99)/64.f);
    std::vector<string> ops={"tall","nativeTall","square","bigSquare","nativeDeep","walk","wideTall","walkSquare","wideDeep"};
    for(auto &op:ops)
        r.pipes[op]=pipeline([NSString stringWithFormat:@".cache/affine-flash/%s.metallib",op.c_str()]);
    auto &l=r.layers[0];
    for(auto matrix:{&l.in,&l.out,&l.up,&l.down,&r.layers[3].in})for(int n:{47,128})@autoreleasepool{
        auto &m=*matrix;
        auto run=[&](string op,Buffer out){
            bool swap=op.starts_with("walk");
            int cols=op.ends_with("Deep")?32:64;
            int rows=op.ends_with("Deep")||op.ends_with("Square")||op=="square"?64:32;
            r.beginGPU();
            r.bind(op.c_str(),{m.tape,m.scales,m.biases,r.mix,out},true);
            r.arg(5,m.k);r.arg(6,m.n);r.arg(7,n);
            int blocks=(n+rows-1)/rows;
            r.launch((swap?blocks:m.n/cols)*128,128,swap?m.n/cols:blocks);
            r.finishGPU();
            return (r.cmd.GPUEndTime-r.cmd.GPUStartTime)*1000;
        };
        Json row={{"k",m.k},{"n",m.n},{"m",n}};
        run("shared",ref);
        for(auto &op:ops){
            run(op,r.temp);
            if(memcmp(ref.contents,r.temp.contents,m.n*n*4))throw std::runtime_error(op+" output changed");
        }
        for(int i=0;i<int(ops.size())*(n==128?2:0);i++){
            for(auto &op:ops)row["ms"][op].push_back(run(op,r.temp));
            std::rotate(ops.begin(),ops.begin()+1,ops.end());
        }
        std::cout<<row.dump()<<std::endl;
    }
}}catch(const std::exception &e){std::cerr<<e.what()<<std::endl;return 1;}
