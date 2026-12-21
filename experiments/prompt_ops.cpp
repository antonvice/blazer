// Rotate stock and Mojo on identical graph inputs. Include nonzero replay,
// tests below the dispatch threshold and a real first-layer Q4_K gate matrix.
#include "ffn_stock.h"
#include "json.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
using json=nlohmann::json;
using Clock=std::chrono::steady_clock;
static void require(bool ok){if(!ok)throw std::runtime_error("operator check failed");}
int main(int argc,char **argv) try {
    if (argc!=2) return 2;
    ggml_backend_load_all();
    auto gpu=ggml_backend_init_by_name("MTL0",nullptr);
    require(gpu);
    auto gate=read_file(argv[1]);
    auto weights=ggml_init({2u<<20,nullptr,true});
    auto w=ggml_new_tensor_2d(weights,GGML_TYPE_Q4_K,2560,9216);
    ggml_set_name(w,"blk.0.ffn_gate.weight");
    auto wb=ggml_backend_alloc_ctx_tensors(weights,gpu);
    require(wb && ggml_nbytes(w)==gate.size());
    ggml_backend_buffer_set_usage(wb,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_tensor_set(w,gate.data(),0,gate.size());
    const bool fused=getenv("LAB_TEST_FUSED");
    const auto lengths=fused?std::vector<int>{31,32,33,48,65,112,512,513}:std::vector<int>{31,32,48,112,512};
    for(int n:lengths){
        auto ctx=ggml_init({4u<<20,nullptr,true});
        auto tensor=[&](int a,int b,int d){return ggml_new_tensor_4d(ctx,GGML_TYPE_F32,a,b,d,1);};
        auto q=tensor(128,16,n),k=tensor(128,16,n),v=tensor(128,32,n);
        auto g=tensor(1,32,n),b=tensor(1,32,n),s=tensor(128,128,32);
        auto pk=tensor(128,16,4),pv=tensor(128,32,4),pg=tensor(1,32,8);
        auto rep=ggml_new_tensor_1d(ctx,GGML_TYPE_I32,1);
        auto x=tensor(2560,n,1),a=tensor(9216,n,1),u=tensor(9216,n,1);
        auto delta=ggml_gated_delta_net_ext(ctx,q,k,v,g,b,s,pk,pv,pg,rep,false);
        auto keep=ggml_gated_delta_net_ext(ctx,q,k,v,g,b,s,pk,pv,pg,rep,true);
        auto act=ggml_swiglu_split(ctx,a,u);
        auto mm=ggml_mul_mat(ctx,w,x);
        auto buf=ggml_backend_alloc_ctx_tensors(ctx,gpu);
        require(buf);
        uint32_t rng=9;
        for(auto t:{q,k,v,g,b,s,pk,pv,pg,x,a,u}){
            std::vector<float> data(ggml_nelements(t));
            for(size_t i=0;i<data.size();i++){
                rng=1664525u*rng+1013904223u;
                float z=(rng>>8)/16777216.f;
                data[i]=t==b||(t==pg&&i>=128)?z:t==g||t==pg?-0.05f*z:(z-0.5f)*(t==a?20.f:0.2f);
            }
            ggml_backend_tensor_set(t,data.data(),0,ggml_nbytes(t));
        }
        int32_t replay=n%3+2;
        ggml_backend_tensor_set(rep,&replay,0,4);
        auto test=[&](ggml_tensor *y,const char *label,const char *env,std::vector<std::string> modes){
            auto graph=ggml_new_graph(ctx);
            ggml_build_forward_expand(graph,y);
            std::vector<float> gold(ggml_nelements(y)),values(gold.size());
            json report={{"op",label},{"n",n},{"replay",replay}};
            int count=modes.size();
            const bool timed=n==48||n==112||n==512;
            const int rounds=fused?15:12;
            for(int r=-1;r<(timed && y!=keep?rounds:0);r++)for(int i=0;i<count;i++){
                const auto &mode=modes[(r+1+i)%count];
                if(mode=="stock")unsetenv(env);else setenv(env,mode.c_str(),1);
                if(r<0){
                    setenv("LAB_PREFILL_TRACE","1",1);
                    fprintf(stderr,"CHECK %s %s %d\n",label,mode.c_str(),n);
                    ggml_backend_tensor_memset(y,255,0,ggml_nbytes(y));
                }else unsetenv("LAB_PREFILL_TRACE");
                auto start=Clock::now();
                require(ggml_backend_graph_compute(gpu,graph)==GGML_STATUS_SUCCESS);
                ggml_backend_synchronize(gpu);
                const double ms=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
                if(r>=0){report["times"][r][mode]=ms;continue;}
                ggml_backend_tensor_get(y,values.data(),0,ggml_nbytes(y));
                if(i==0)gold=values;
                double peak=0,err=0,norm=0;
                for(size_t j=0;j<values.size();j++){
                    const double d=double(values[j])-gold[j];
                    peak=std::max(peak,std::abs(d));
                    err+=d*d;norm+=double(gold[j])*gold[j];
                }
                report["checks"][mode]={{"peak",peak},{"rel",std::sqrt(err/norm)},{"first_ms",ms}};
                if(fused)fprintf(stderr,"ERRORS %s peak=%g rel=%g\n",mode.c_str(),peak,std::sqrt(err/norm));
                require(norm>0 && err<1e-8*norm && peak<0.001);
                if(n<32||n>512||y==keep) require(peak==0);
            }
            unsetenv(env);
            std::cout<<report<<std::endl;
        };
        if(fused && getenv("LAB_TEST_SHARED") && !std::strcmp(getenv("LAB_TEST_SHARED"),"blocked")){
            test(mm,"matrix","LAB_FUSED",{"stock","wide16","shared","block8","block8x2"});
        }else if(fused && getenv("LAB_TEST_SHARED")){
            test(mm,"matrix","LAB_FUSED",{"stock","wide16","shared","padded","ping"});
        }else if(fused){
            test(mm,"matrix","LAB_FUSED",{"stock","16","32","wide16","wide32"});
        }else{
            test(delta,"delta","LAB_DELTA",{"stock","1","2","4"});
            test(keep,"keep","LAB_DELTA",{"stock","2"});
            test(act,"activation","LAB_ACT",{"stock","4","8"});
            test(mm,"matrix","LAB_EXPAND",{"stock","half"});
        }
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_buffer_free(wb);
    ggml_free(weights);
    ggml_backend_free(gpu);
}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
