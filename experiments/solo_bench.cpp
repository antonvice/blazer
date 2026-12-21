// One graph, 32 independent FFNs with distinct real Qwen weights. All input
// uploads and per-layer reference checks happen outside the timing window.
#include "ffn_stock.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

constexpr int layers=32, width=2560, rows=9216;
struct Pair { ggml_tensor *x, *g, *u, *y; };

int main(int argc,char **argv) try {
    if(argc!=4 && argc!=5) return 2;
    int modes=std::stoi(argv[2]), rounds=std::stoi(argv[3]);
    int selected=argc==5?std::stoi(argv[4]):-1;
    if(argc==5 && (selected<0 || selected>=modes-1)) return 2;
    if(selected>=0)modes=2;
    if(modes<1 || modes>10 || rounds<0) return 2;
    auto file=gguf_init_from_file(argv[1],{true,nullptr});
    std::ifstream data(argv[1],std::ios::binary);
    if(!file || !data) throw std::runtime_error("GGUF open failed");
    ggml_backend_load_all();
    auto gpu=ggml_backend_init_by_name("MTL0",nullptr);
    auto ctx=ggml_init({2u<<20,nullptr,true});
    if(!gpu || !ctx) throw std::runtime_error("Metal init failed");
    auto graph=ggml_new_graph(ctx);
    Pair f[layers];
    for(auto &p:f) {
        p.x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,1);
        p.g=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,width,rows);
        p.u=ggml_new_tensor_2d(ctx,GGML_TYPE_Q4_K,width,rows);
        p.y=ggml_swiglu_split(ctx,ggml_mul_mat(ctx,p.g,p.x),ggml_mul_mat(ctx,p.u,p.x));
        ggml_build_forward_expand(graph,p.y);
    }
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
    if(!buf) throw std::runtime_error("allocation failed");
    std::vector<char> w(ggml_nbytes(f[0].g));
    const char *inputs[]={"explain","config","edit","extract"};
    size_t bytes=0;
    for(int i=0;i<layers;i++) {
        auto &p=f[i];
        auto x=read_file(std::string(".cache/verify30/")+inputs[i%4]+"-ffn/input.f32");
        if(x.size()!=4*ggml_nbytes(p.x)) throw std::runtime_error("input shape");
        ggml_backend_tensor_set(p.x,x.data()+(i/4%4)*ggml_nbytes(p.x),0,ggml_nbytes(p.x));
        for(auto t:{p.g,p.u}){
            auto key="blk."+std::to_string(i)+(t==p.g?".ffn_gate.weight":".ffn_up.weight");
            auto id=gguf_find_tensor(file,key.c_str());
            if(id<0 || gguf_get_tensor_size(file,id)!=w.size() || gguf_get_tensor_type(file,id)!=GGML_TYPE_Q4_K)
                throw std::runtime_error(key);
            data.seekg(gguf_get_data_offset(file)+gguf_get_tensor_offset(file,id));
            if(!data.read(w.data(),w.size()))throw std::runtime_error("short tensor");
            ggml_set_name(t,key.c_str());
            ggml_backend_tensor_set(t,w.data(),0,w.size());
            bytes+=w.size();
        }
    }
    gguf_free(file);
    std::vector<float> ref(layers*rows),out(layers*rows);
    using Clock=std::chrono::steady_clock;
    for(int r=-3;r<rounds;r++)for(int j=0;j<modes;j++){
        int slot=(j+std::max(0,r))%modes-1;
        if(slot>=0 && selected>=0)slot=selected;
        if(slot<0)unsetenv("LAB_SOLO");
        else setenv("LAB_SOLO",std::to_string(slot).c_str(),1);
        if(!rounds)fprintf(stderr,"CASE %d\n",slot);
        auto start=Clock::now();
        if(ggml_backend_graph_compute(gpu,graph)!=GGML_STATUS_SUCCESS)return 3;
        ggml_backend_synchronize(gpu);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if(r==-3){
            for(int k=0;k<layers;k++)
                ggml_backend_tensor_get(f[k].y,out.data()+k*rows,0,rows*sizeof(float));
            if(slot<0)ref=out;
            double peak=0,rel=0;
            for(int k=0;k<layers;k++){
                double norm=0,err=0;
                for(int i=k*rows;i<(k+1)*rows;i++){
                    double diff=double(out[i])-ref[i];
                    peak=std::max(peak,std::abs(diff));
                    norm+=double(ref[i])*ref[i];
                    err+=diff*diff;
                }
                if(!(norm>0 && err<1e-8*norm))throw std::runtime_error("relative error on layer "+std::to_string(k));
                rel=std::max(rel,std::sqrt(err/norm));
            }
            printf("{\"slot\":%d,\"bytes\":%zu,\"peak\":%.9g,\"max_layer_relative_l2\":%.9g}\n",slot,bytes,peak,rel);
        }
        if(r>=0)printf("{\"slot\":%d,\"round\":%d,\"ms\":%.6f}\n",slot,r,ms);
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
} catch(const std::exception &e){
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
