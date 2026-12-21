// Stock and Mojo on the same MLX C++ stream and arrays, including casts and synchronization.
#include "affine_mlx.h"
#include <chrono>
#include <iostream>
#include "json.hpp"
namespace mx=mlx::core;
using Json=nlohmann::json;
using Clock=std::chrono::steady_clock;

// Exercise the public entry point, including lazy views and nonzero buffer offsets.
void check(mx::array w, mx::array s, mx::array b, int bits) {
    int k=w.shape(1)*32/bits;
    std::vector<float> data(66*k);
    for(int i=0;i<66*k;i++)data[i]=float(i%37-18)/16;
    auto x=mx::astype(mx::array(data.begin(),{66,k},mx::float32),mx::bfloat16);
    for(int m:{1,14,15,16,17,24,25,32,33,48,49,65})for(int n:{63,64,128}){
        auto cut=[n](const mx::array& a){return mx::slice(a,{1,0},{1+n,a.shape(1)});};
        auto u=mx::slice(x,{1,0},{1+m,k}), v=cut(w), scale=cut(s), bias=cut(b);
        if(n==128)u=mx::transpose(mx::reshape(u,{k,m}));
        else mx::eval(u,v,scale,bias);
        auto y=lab::affine_mm(u,v,scale,bias,bits);
        bool active=std::string(y.primitive().name())=="MojoAffineTile";
        bool custom=m==15||m==16||(bits==2&&m>=17&&m<=24)||(m>=33&&m<=48);
        if(active!=(custom && n%64==0))throw std::runtime_error("unexpected dispatch");
        auto ref=mx::quantized_matmul(u,v,scale,bias,true,64,bits);
        if(!mx::array_equal(y,ref).item<bool>())throw std::runtime_error("view or fallback mismatch");
        auto z=lab::affine_mm(mx::expand_dims(u,0),v,scale,bias,bits);
        if(!mx::array_equal(z,mx::expand_dims(ref,0)).item<bool>())throw std::runtime_error("batch mismatch");
    }
    std::cout<<bits<<" bit, 36 dispatch and view checks passed in both ranks\n";
}

int main(int argc,char**argv) try {
    if(argc!=3) return 2;
    bool tune=std::string(argv[2])=="tune";
    bool policy=std::string(argv[2])=="policy";
    bool native=tune||policy||std::string(argv[2])=="native";
    bool test=std::string(argv[2])=="test";
    if(!native && !test && std::string(argv[2])!="screen") return 2;
    int bits=std::stoi(argv[1]);
    if(bits!=2 && bits!=4)return 2;
    std::string dir=".cache/bench001/mlx"+std::to_string(bits);
    auto weights=mx::load_safetensors(dir+"/model.safetensors").first;
    std::vector<std::string> arms{"mlx","a","tile","short","wide","shared","exact"};
    using namespace lab::detail;
    const std::map<std::string,Layout> layouts{
        {"a",{"a",0,8,false}}, {"tile",{"tile",32,2,false}}, {"short",{"short",16,2,false}},
        {"wide",{"wide",32,1,false}}, {"shared",{"shared",32,2,false}}, {"exact",{"exact",32,2,false}},
        {"mini",mini},{"native",{"native",32,2,true}},{"coop",{"coop",32,4,true}},
        {"micro",{"micro",32,4,true}}, {"fat",{"fat",32,1,true}}, {"deep",{"deep",64,2,true}},
        {"compact",{"compact",16,2,true}}, {"mid",mid}};
    std::vector<int> lengths{2,7,8,16,24,31,32,33,48,64};
    if(native) {
        arms={"mlx","mini","native","coop"};
        lengths={9,12,15,16,17,24,31,32,33,48,64};
    }
    if(tune){
        arms={"mlx","mini","native","micro","fat","compact","deep","mid"};
        lengths={15,16,17,20,24,25,31,32,33,40,48,49,63,64};
    }
    if(policy){
        arms={"mlx","auto"};
        lengths={14,15,16,18,19,21,23,26,32,34,36,39,42,45,47,50,64};
    }
    for(std::string role:{"gate","down","in","out"}) {
        std::string name="language_model.model.layers.0.";
        name+=role=="gate"||role=="down"?"mlp."+role+"_proj":role=="in"?"linear_attn.in_proj_qkv":"linear_attn.out_proj";
        auto w=weights.at(name+".weight"),s=weights.at(name+".scales"),b=weights.at(name+".biases");
        if(test){check(w,s,b,bits);return 0;}
        int n=w.shape(0), k=w.shape(1)*32/bits;
        for(int m:lengths) {
            std::vector<float> data(m*k);
            for(int i=0;i<m*k;i++) data[i]=((i*43+i/11+17)%251-125)/64.f;
            auto x=mx::astype(mx::array(data.begin(),{m,k},mx::float32),mx::bfloat16);
            mx::eval(x,w,s,b);
            auto project=[&](const std::string &arm) {
                if(arm=="mlx") return mx::quantized_matmul(x,w,s,b,true,64,bits);
                if(arm=="auto")return lab::affine_mm(x,w,s,b,bits);
                auto y=lab::detail::project(x,w,s,b,bits,layouts.at(arm));
                if(std::string(y.primitive().name())!=(native?"MojoAffineTile":"AsType")) throw std::runtime_error("unexpected fallback");
                return y;
            };
            auto ref=mx::astype(project("mlx"),mx::float32);
            mx::eval(ref);
            Json record={{"role",role},{"bits",bits},{"m",m},{"n",n},{"k",k}};
            for(auto &arm:arms) {
                auto a=mx::astype(project(arm),mx::float32);
                mx::eval(a);
                double l2=0, norm=0,maxdiff=0;
                int same=0;
                for(int j=0;j<n*m;j++) {
                    double u=ref.data<float>()[j], d=a.data<float>()[j]-u;
                    same+=d==0; l2+=d*d; norm+=u*u; maxdiff=std::max(maxdiff,std::abs(d));
                }
                record["check"][arm]={{"same",same},{"max_abs",maxdiff},{"rel",sqrt(l2/norm)}};
                if(!(l2/norm<0.0001) || (native && (policy||m>=15) && same!=n*m)) throw std::runtime_error(arm+" numerical mismatch "+record.dump());
            }
            int rounds=native?8:7;
            for(int r=0;r<2*rounds;r++) {
                for(auto &arm:arms) {
                    auto begin=Clock::now();
                    auto y=project(arm);
                    mx::eval(y);
                    record["us"][arm].push_back(std::chrono::duration<double,std::micro>(Clock::now()-begin).count());
                }
                std::rotate(arms.begin(),arms.begin()+1,arms.end());
                if(r+1==rounds) std::reverse(arms.begin(),arms.end());
            }
            std::cout<<record.dump()<<std::endl;
        }
    }
} catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
