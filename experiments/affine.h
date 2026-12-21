// MLX-LM affine Qwen3.5-4B only. Keep packed words, scales and biases in native order.
struct Affine {
    const Tape &file;
    int bits;
    const string root="language_model.model.";
    static float scalar(uint16_t x){return std::bit_cast<float>(unsigned(x)<<16);}
    const Json &tensor(const string &name,const string &type,std::vector<size_t> shape)const{
        auto &h=file.header.at(root+name);
        if(h.at("dtype")!=type||h.at("shape")!=shape)throw std::runtime_error("unexpected "+name);
        return h;
    }
    Buffer vector(string name,size_t n,bool norm=false)const{
        tensor(name,"BF16",name.ends_with("conv1d.weight")?std::vector<size_t>{8192,4,1}:std::vector<size_t>{n});
        auto src=file.get<uint16_t>(root+name,n);
        auto dst=alloc(n*4);
        // The existing RMS kernels add one. MLX-LM has already folded that offset.
        for(size_t i=0;i<n;i++)ptr(dst)[i]=scalar(src[i])-float(norm);
        return dst;
    }
    void matrix(Matrix &m,int k,std::vector<string> names,bool gated=false)const{
        m.k=k;m.n=0;
        for(auto &p:names)m.n+=file.header.at(root+p+".weight").at("shape").at(0).get<int>();
        if(m.n%8||k%512)throw std::runtime_error("unaligned affine matrix");
        auto pack=[&](string suffix,string type,int cols,int bytes){
            size_t pitch=cols*bytes;
            auto dst=alloc(m.n*pitch);
            int row=0;
            for(auto &p:names){
                auto key=p+suffix;
                auto n=file.header.at(root+key).at("shape").at(0).get<size_t>();
                tensor(key,type,{n,size_t(cols)});
                if(suffix!=".weight"&&n!=file.header.at(root+p+".weight").at("shape").at(0))
                    throw std::runtime_error("invalid affine metadata");
                auto src=file.get<uint8_t>(root+key,pitch*n);
                auto copy=[&](int at,int from,int rows){
                    memcpy((char*)dst.contents+pitch*at,src+pitch*from,pitch*rows);
                };
                // MLX stores Q and its gate interleaved by head. Our graph expects Q,K,V,gate.
                if(gated&&row==0){
                    if(n!=8192)throw std::runtime_error("unexpected gated query shape");
                    for(int h=0;h<16;h++){
                        copy(h*256,h*512,256);
                        copy(6144+h*256,h*512+256,256);
                    }
                    row=4096;
                }else{copy(row,0,n);row+=n;}
            }
            return dst;
        };
        m.tape=pack(".weight","U32",k*bits/32,4);
        m.scales=pack(".scales","BF16",k/64,2);
        m.biases=pack(".biases","BF16",k/64,2);
    }
    void load(Layer &l,int i)const{
        string p="layers."+std::to_string(i)+".";
        l.pre=vector(p+"input_layernorm.weight",K,true);
        l.post=vector(p+"post_attention_layernorm.weight",K,true);
        matrix(l.up,K,{p+"mlp.up_proj",p+"mlp.gate_proj"});
        matrix(l.down,9216,{p+"mlp.down_proj"});
        l.recurrent=i%4!=3;
        if(l.recurrent){
            p+="linear_attn.";
            matrix(l.in,K,{p+"in_proj_qkv",p+"in_proj_z",p+"in_proj_b",p+"in_proj_a"});
            matrix(l.out,4096,{p+"out_proj"});
            l.a=vector(p+"conv1d.weight",8192*4);
            tensor(p+"A_log","F32",{32});
            l.b=alloc(128,file.get<float>(root+p+"A_log",32));
            l.c=vector(p+"dt_bias",32);
            l.d=vector(p+"norm.weight",128);
            l.history=alloc(8192*16);l.ssm=alloc(32*128*128*4);
        }else{
            p+="self_attn.";
            matrix(l.in,K,{p+"q_proj",p+"k_proj",p+"v_proj"},true);
            matrix(l.out,4096,{p+"o_proj"});
            l.a=vector(p+"q_norm.weight",256,true);
            l.b=vector(p+"k_norm.weight",256,true);
            l.history=alloc(CTX*8*headBytes());
        }
        if(l.up.n!=18432||l.down.n!=K||l.out.n!=K||l.in.n!=(l.recurrent?12352:10240))
            throw std::runtime_error("wrong Qwen3.5-4B dimensions");
    }
    void lookup(const Matrix &m,int id,float *x)const{
        auto w=(const uint32_t*)m.tape.contents+size_t(id)*K*bits/32;
        auto s=(const uint16_t*)m.scales.contents+id*K/64;
        auto b=(const uint16_t*)m.biases.contents+id*K/64;
        for(int i=0;i<K;i++){
            int code=(w[i*bits/32]>>(i*bits%32))&((1<<bits)-1);
            x[i]=bf(code*scalar(s[i/64])+scalar(b[i/64]));
        }
    }
};
