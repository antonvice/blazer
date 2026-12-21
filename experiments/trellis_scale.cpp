// Replay the final multiply order of each layer-zero projection. Build with -ffp-contract=off.
#include "trellis.h"
#include <cmath>
#include <iostream>

template<class T> std::vector<T> readTrace(string path,size_t n){
    std::vector<T> v(n);
    if(!std::ifstream(".cache/uzu/next/"+path,std::ios::binary).read((char*)v.data(),sizeof(T)*n))
        throw std::runtime_error(path);
    return v;
}
int main(){
    Tape t(".cache/uzu/split/model.safetensors");
    auto test=[&](string op,string part,string ref,int n,int k){
        string name="decoder.transformer.layers.0."+part+".weights";
        Format fmt(t.spec(name).at("quantization_spec"),k);
        auto codes=t.get<uint8_t>(name+".quantized.codes",n*fmt.stride);
        auto sc=t.get<float>(name+".quantized.scales",n);
        auto q=readTrace<int8_t>("wide/"+op+".q",24*k);
        auto meta=readTrace<float>("wide/"+op+".meta",48);
        auto target=readTrace<uint16_t>("uzu/"+ref+"-output",24*n);
        int errors[2][3]={};
        std::vector<int8_t> w(k);
        for(int i=0;i<n;i++){
            fmt.unpack(codes+i*fmt.stride,w.data());
            for(int r=0;r<24;r++){
                int dot=0;
                for(int j=0;j<k;j++)dot+=w[j]*q[r*k+j];
                float a=meta[r*2],b=sc[i],off=meta[r*2+1];
                int u=0;
                for(float y:{dot*fmt.scale+off,fmaf(dot,fmt.scale,off)}){
                    int v=0;
                    for(float z:{y*b*a,y*a*b,y*(b*a)}){
                        unsigned f=std::bit_cast<unsigned>(z);
                        errors[u][v++]+=((f+32767+((f>>16)&1))>>16)!=target[r*n+i];
                    }
                    u++;
                }
            }
        }
        std::cout<<Json{{"op",op},{"separate",errors[0]},{"fma",errors[1]}}.dump()<<'\n';
    };
    test("in","mixer.body.in_proj","006-GemmTrellis",12352,2560);
    test("out","mixer.body.out_proj","021-GemmTrellisReduce",2560,4096);
    test("up","mlp.body.up_projection","027-GemmTrellis",18432,2560);
    test("down","mlp.body.down_projection","033-GemmTrellisReduce",2560,9216);
}
