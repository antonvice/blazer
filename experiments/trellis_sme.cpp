// Compare one CPU thread on 16 real prompt rows. Both paths emit token-major int32.
#include "trellis.h"
#include <chrono>
#include <iostream>
#include "trellis_pack.h"
extern "C" void trellis_dot4(const int8_t*,const int8_t*,size_t,int*);
using Bytes=std::vector<int8_t>;
using Clock=std::chrono::steady_clock;
template<class F> double ms(F fn){
    auto t=Clock::now();fn();
    return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
}
void pack(const Bytes &a,Bytes &b,int k){
    for(size_t base=0;base<a.size();base+=16*k)
        pack16(a.data()+base,b.data()+base,k);
}
int main(){
    if(!hasSME())return 2;
    Tape t(".cache/uzu/split/model.safetensors");
    for(const string op:{"in","up","down"}){
        const int n=op=="in"?12352:op=="up"?18432:2560,k=op=="down"?9216:2560;
        string name="decoder.transformer.layers.0."+(op=="in"?"mixer.body.in_proj":("mlp.body."+op+"_projection"))+".weights";
        Format fmt(t.spec(name).at("quantization_spec"),k);
        auto codes=t.get<uint8_t>(name+".quantized.codes",n*fmt.stride);
        Bytes x(16*k),xp(x.size()),w(n*k),wp(w.size());
        if(!std::ifstream(".cache/uzu/next/ours/"+op+".q",std::ios::binary).read((char*)x.data(),x.size()))return 3;
        for(int i=0;i<n;i++)fmt.unpack(codes+i*fmt.stride,&w[i*k]);
        double prep=ms([&]{pack(w,wp,k);});
        std::vector<int> base(16*n),tile(16*n),out(16*n);
        auto sdot=[&]{
            for(int i=0;i<n;i+=4)for(int j=0;j<16;j++)trellis_dot4(&w[i*k],&x[j*k],k,&base[j*n+i]);
        };
        auto sme=[&]{
            pack(x,xp,k);
            sme_prompt(wp.data(),xp.data(),tile.data(),k,n);
            for(int i=0;i<n;i++)for(int j=0;j<16;j++)out[j*n+i]=tile[16*i+j];
        };
        sdot();sme();
        for(int trial=0;trial<10;trial++){
            double a,b;
            if(trial%2){a=ms(sdot);b=ms(sme);}else{b=ms(sme);a=ms(sdot);}
            if(prep<=0||a<=0||b<=0||base!=out)throw std::runtime_error("SDOT and SME differ on "+op);
            std::cout<<Json{{"op",op},{"trial",trial},{"n",n},{"k",k},{"weight_pack_ms",prep},
                {"sdot_ms",a},{"sme_ms",b},{"equal",out.size()}}.dump()<<std::endl;
        }
    }
}
