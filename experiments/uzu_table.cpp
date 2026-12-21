// Split the tied matrix for Uzu 0.7.5. The original tape remains the readout.
#include "trellis.h"
#include <filesystem>
namespace fs=std::filesystem;
int main(int argc,char **argv){
    if(argc!=3)return 2;
    fs::path src=argv[1],dst=argv[2];
    Tape t((src/"model.safetensors").c_str());
    constexpr int N=248320,K=2560,D=5,H=K/D;
    const string name="decoder.embedding.embedding",in="decoder.embedding.input_embedding",out="decoder.embedding.output_embedding";
    Format f(t.spec(name+".quantized"),K);
    auto codes=t.get<uint8_t>(name+".quantized.codes",N*f.stride);
    auto scales=t.get<float>(name+".quantized.scales",N);
    auto signs=t.get<int32_t>(name+".incoherence_signs.signs",K);
    auto mix=t.get<float>(name+".incoherence_signs.orthogonal_factor",D*D);
    Json spec=t.spec(name);
    spec["quantization_spec"]["layout"]="output_input";
    spec["incoherence_spec"]["processing_mode"]="input";
    Json header;
    for(auto &[key,v]:t.header.items()){
        if(key!="__metadata__")header[key.starts_with(name)?out+key.substr(name.size()):key]=v;
    }
    auto &meta=header["__metadata__"];
    for(auto &[key,v]:t.header.at("__metadata__").items())if(!key.starts_with(name))meta[key]=v;
    meta[out+".spec"]=spec.dump();
    meta[out+".quantized.spec"]=spec["quantization_spec"].dump();
    meta[out+".quantized.dtype"]="\"float32\"";
    meta[in+".spec"]=R"({"type":"FullPrecisionSpec","layout":"input_output"})";
    header[in+".weights"]={{"dtype","BF16"},{"shape",{N,K}},{"data_offsets",{t.size,t.size+size_t(N)*K*2}}};
    auto cfg=Json::parse(std::ifstream(src/"config.json"));
    cfg["decoder_config"]["embedding_config"]["type"]="UntiedEmbeddingConfig";
    if(!fs::create_directory(dst))throw std::runtime_error("use a fresh output directory");
    fs::copy_file(src/"tokenizer.json",dst/"tokenizer.json");
    std::ofstream(dst/"config.json")<<cfg.dump();
    std::ofstream file(dst/"model.safetensors",std::ios::binary);
    file.exceptions(std::ios::failbit|std::ios::badbit);
    string h=header.dump();
    h.resize((h.size()+7)&~7,' ');
    uint64_t n=h.size();
    file.write((char*)&n,8).write(h.data(),n).write((const char*)t.bytes,t.size);
    // Transpose of Uzu's input rotation. H is orthogonal and self-inverse.
    constexpr int chunk=4096;
    std::vector<uint16_t> buffer(chunk*K);
    auto table=buffer.data();
    for(int r=0;r<N;r+=chunk){
        int rows=std::min(chunk,N-r);
        dispatch_apply(rows,DISPATCH_APPLY_AUTO,^(size_t i){
            int8_t w[K]; float x[K];
            f.unpack(codes+(r+i)*f.stride,w);
            for(int j=0;j<K;j++)x[j]=w[j]*f.scale+f.offsets[j%4];
            for(int step=D;step<K;step*=2)
                for(int j=0;j<K;j+=2*step)for(int u=j;u<j+step;u++){
                    float a=x[u],b=x[u+step]; x[u]=a+b; x[u+step]=a-b;
                }
            for(int j=0;j<K;j+=D)for(int m=0;m<D;m++){
                float a=0;
                for(int l=0;l<D;l++)a+=x[j+l]*mix[l*D+m];
                float y=a*signs[j+m]*(scales[r+i]/sqrtf(H));
                auto b=std::bit_cast<uint32_t>(y);
                table[i*K+j+m]=(b+0x7fffu+((b>>16)&1))>>16;
            }
        });
        file.write((char*)table,rows*K*2);
    }
}
