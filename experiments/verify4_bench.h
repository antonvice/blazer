// Time complete synchronized graphs. The caller supplies the same buffers
// for all kernels in a rotation. No tracing or CPU copies in timed iterations.
static void four_screen(ggml_backend_t gpu, ggml_cgraph *graph, ggml_tensor *out,
                        const std::vector<char> &reference, bool head) {
    const int n=head?248320:9216;
    const char *flag=head?"LAB_V4_HEAD":"LAB_V4_FFN";
    if(reference.size()!=4*n*sizeof(float) || ggml_nbytes(out)!=reference.size())
        throw std::runtime_error("wrong four-position reference");
    std::vector<float> gold(4*n), values(4*n);
    memcpy(gold.data(),reference.data(),reference.size());
    std::vector<std::string> modes=head ?
        std::vector<std::string>{"stock","head1","head2","head4","narrow2","scale2","scale4"} :
        std::vector<std::string>{"stock","ffn1","ffn2"};
    const bool mma=head && getenv("LAB_V4_MMA");
    if(mma)modes={"stock","narrow2","mma1","mma2","mma4"};
    const char *selected=getenv("LAB_V4_CONFIRM");
    if(selected){
        if(std::find(modes.begin()+1,modes.end(),selected)==modes.end())
            throw std::runtime_error("unknown confirmation kernel");
        modes={"stock",selected};
    }
    const int count=modes.size(), rounds=selected?28:(mma?40:42);
    for(int r=-3;r<rounds;r++) for(int j=0;j<count;j++){
        const auto &mode=modes[(r+3+(r%2?count-j:j))%count];
        if(mode=="stock")unsetenv(flag); else setenv(flag,mode.c_str(),1);
        if(r==-3){
            setenv("LAB_V4_TRACE","2",1);
            ggml_backend_tensor_memset(out,255,0,ggml_nbytes(out));
        }else unsetenv("LAB_V4_TRACE");
        const auto start=Clock::now();
        if(ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS)
            throw std::runtime_error("graph failed");
        ggml_backend_synchronize(gpu);
        const auto ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(r>=0)printf("%d %s %.7f\n",r,mode.c_str(),ms);
        if(r!=-3)continue;
        ggml_backend_tensor_get(out,values.data(),0,reference.size());
        for(int t=0;t<4;t++){
            double peak=0,err=0,norm=0;
            auto a=gold.data()+t*n,b=values.data()+t*n;
            for(int l=0;l<n;l++){
                const double d=double(b[l])-a[l];
                peak=std::max(peak,std::abs(d));
                err+=d*d;norm+=double(a[l])*a[l];
            }
            const auto p=std::max_element(a,a+n)-a,q=std::max_element(b,b+n)-b;
            fprintf(stderr,"V4_CHECK %s %d %.9g %.9g %td %td\n",mode.c_str(),t,peak,std::sqrt(err/norm),p,q);
            if(!(norm>0 && peak<(head?0.001:0.0001) && err<1e-10*norm && (!head || p==q)))
                throw std::runtime_error("four-position output mismatch");
        }
    }
}

static void four_ffn(const std::string &dir){
    auto gate=read_file(dir+"gate.q4k"),up=read_file(dir+"up.q4k");
    auto input=read_file(dir+"input.f32"),ref=read_file(dir+"swiglu.f32");
    if(input.size()!=4*2560*sizeof(float))throw std::runtime_error("bad FFN input");
    StockFFN f(input,gate,up,9216,4);
    four_screen(f.gpu,f.graph,f.y,ref,false);
    // The fusion must leave a required intermediate and shorter batches alone.
    setenv("LAB_V4_FFN","ffn1",1);
    setenv("LAB_V4_TRACE","2",1);
    fprintf(stderr,"V4_FALLBACK\n");
    ggml_set_output(f.y->src[0]);
    if(!f.compute())throw std::runtime_error("required result fallback failed");
    for(int n:{1,2}){
        auto short_input=input;
        short_input.resize(n*2560*sizeof(float));
        StockFFN short_graph(short_input,gate,up,9216,n);
        if(!short_graph.compute())throw std::runtime_error("short FFN fallback failed");
    }
}
