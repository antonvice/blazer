// Compare identical graphs on the same device. Change only the projection dispatch.
#include "ffn_stock.h"
#include "gguf.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

constexpr int rows = 248320, width = 2560;
using Clock = std::chrono::steady_clock;
#include "verify4_bench.h"

int main(int argc, char **argv) try {
    const bool confirm = argc == 4 && std::string(argv[3])=="confirm";
    const bool four = argc == 4 && std::string(argv[3])=="four";
    const bool ffn = argc == 4 && std::string(argv[3])=="four-ffn";
    if (argc != 3 && !confirm && !four && !ffn) return 2;
    const std::string dir = std::string(argv[2]) + "/";
    if(ffn){four_ffn(dir);return 0;}
    const int batch=four?4:2;
    const auto input = read_file(dir+"input.f32"), ref = read_file(dir+"logits.f32");
    if (input.size()!=batch*width*sizeof(float) || ref.size()!=batch*rows*sizeof(float)) return 2;
    std::vector<float> gold(batch*rows);
    memcpy(gold.data(), ref.data(), ref.size());
    ggml_backend_load_all();
    auto gpu = ggml_backend_init_by_name("MTL0", nullptr);
    auto ctx = ggml_init({4u<<20,nullptr,true});
    auto meta = gguf_init_from_file(argv[1], {true,nullptr});
    if (!gpu || !ctx || !meta) throw std::runtime_error("cannot load model or Metal");
    int i = gguf_find_tensor(meta,"token_embd.weight");
    auto w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, width, rows);
    if (i<0 || gguf_get_tensor_size(meta,i)!=ggml_nbytes(w) || gguf_get_tensor_type(meta,i)!=w->type)
        throw std::runtime_error("unexpected tied weight");
    auto x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, width, batch);
    auto one = ggml_view_2d(ctx, x, width, 1, x->nb[1], 0);
    ggml_tensor *ys[] = {ggml_mul_mat(ctx,w,one),ggml_mul_mat(ctx,w,x)};
    ggml_cgraph *graphs[] = {ggml_new_graph(ctx),ggml_new_graph(ctx)};
    for(int k=0;k<2;k++) ggml_build_forward_expand(graphs[k],ys[k]);
    auto buf = ggml_backend_alloc_ctx_tensors(ctx, gpu);
    if (!buf) throw std::runtime_error("ggml allocation failed");
    ggml_backend_tensor_set(x,input.data(),0,input.size());
    std::ifstream in(argv[1],std::ios::binary);
    in.seekg(gguf_get_data_offset(meta)+gguf_get_tensor_offset(meta,i));
    std::vector<char> chunk(8<<20);
    for (size_t off=0;off<ggml_nbytes(w);off+=chunk.size()) {
        size_t n=std::min(chunk.size(),ggml_nbytes(w)-off);
        if(!in.read(chunk.data(),n)) throw std::runtime_error("short weight read");
        ggml_backend_tensor_set(w,chunk.data(),off,n);
    }
    gguf_free(meta);
    if(four){
        four_screen(gpu,graphs[1],ys[1],ref,true);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(gpu);
        return 0;
    }
    const char *modes[]={"stock2","pair4","pair2","tiled","four","narrow","compact","stock1","single","first"};
    // Confirm the selected kernel against stock alone, alternating AB and BA.
    for (int r=-4;r<(confirm?40:30);r++) for (int j=0;j<(confirm?2:10);j++) {
        int k=confirm ? 4*((r+4+j)%2) : (r+4+(j%2 ? (j+1)/2 : 10-j/2))%10;
        const int tokens=k<7?2:1;
        auto y=ys[tokens-1];
        setenv(tokens==2?"LAB_Q6":"LAB_Q6_FIRST",modes[k],1);
        if (r==-4) {
            setenv("LAB_Q6_TRACE","1",1);
            ggml_backend_tensor_memset(y,255,0,ggml_nbytes(y)); // detect skipped writes
        } else unsetenv("LAB_Q6_TRACE");
        auto start=Clock::now();
        if (ggml_backend_graph_compute(gpu, graphs[tokens-1])!=GGML_STATUS_SUCCESS) return 3;
        ggml_backend_synchronize(gpu);
        double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
        if (r>=0) printf("%d %s %.6f\n",r,modes[k],ms);
        if (r!=-4) continue;
        std::vector<float> out(rows*tokens);
        ggml_backend_tensor_get(y,out.data(),0,ggml_nbytes(y));
        for(int t=0;t<tokens;t++) {
            double peak=0,err=0,norm=0;
            auto a=gold.data()+t*rows,b=out.data()+t*rows;
            for(int l=0;l<rows;l++){
                double d=double(b[l])-a[l];
                peak=std::max(peak,std::abs(d));
                err+=d*d;norm+=double(a[l])*a[l];
            }
            auto p=std::max_element(a,a+rows)-a,q=std::max_element(b,b+rows)-b;
            fprintf(stderr,"Q6_CHECK %s %d %.9g %.9g %td %td\n",modes[k],t,peak,std::sqrt(err/norm),p,q);
            if (!(p==q && norm>0 && peak<0.001 && err<1e-10*norm)) return 4;
        }
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(gpu);
} catch(const std::exception &e) {
    fprintf(stderr,"%s\n",e.what());
    return 1;
}
