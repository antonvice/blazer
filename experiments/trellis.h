// QTIP Gaussian tape 2. Reference format and constants in research/uzu/README.md.
#pragma once
#include "json.hpp"
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <dispatch/dispatch.h>
#include <bit>
#include <fstream>
using Json=nlohmann::json;
using std::string;

struct Tape {
    Json header;
    const uint8_t *bytes;
    size_t size;
    explicit Tape(const char *file){
        int fd=open(file,O_RDONLY);
        struct stat st;
        if(fd<0||fstat(fd,&st)||st.st_size<8) throw std::runtime_error(file);
        size=st.st_size;
        auto p=(const uint8_t*)mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);
        close(fd);
        if(p==MAP_FAILED)throw std::runtime_error("mmap");
        uint64_t n; memcpy(&n,p,8);
        if(n>size-8 || n>16000000)throw std::runtime_error("header");
        header=Json::parse(p+8,p+8+n);
        bytes=p+8+n; size-=8+n;
    }
    template<class T> const T *get(const string& name,size_t count)const{
        auto off=header.at(name).at("data_offsets").get<std::array<size_t,2>>();
        if(off[1]>size||off[0]>off[1]||off[1]-off[0]!=count*sizeof(T))throw std::runtime_error(name);
        return reinterpret_cast<const T*>(bytes+off[0]);
    }
    Json spec(const string& name)const{return Json::parse(header.at("__metadata__").at(name+".spec").get<string>());}
};

// Match the host-rounded inverse frequencies used by Uzu for this checkpoint.
inline const auto ropeFrequencies=[]{
    std::array<float,32> f;
    for(int i=0;i<32;i++)f[i]=1.f/std::pow(1e7f,i/32.f);
    return f;
}();

// Each byte gives a signed level. Two-column vectors use only the low two bytes.
inline uint32_t levels(uint32_t state){
    uint32_t x=state*0xcfccb83fu+0x584b4aa3u;
    x=(x^(x>>16))*0x85ebca6bu;
    x^=x>>16;
    uint32_t pairs=x-3*((x>>2)&0x33333333u);
    uint32_t sum=(pairs+(pairs>>4))&0x0f0f0f0fu;
    return (sum<<3)+((3*(x&0x0f0f0f0fu))&0x0f0f0f0fu);
}
struct Format {
    int width,bits,restart,k,stride;
    float scale,offsets[4];
    Format(Json spec,int cols):width(spec.at("vector_width")),bits(spec.at("transition_bits")),
        restart(spec.at("restart_columns")),k(cols){
        if(spec.at("type")!="QtipGaussianSpec"||spec.at("tape")!=2||k%64||
          !((width==2&&bits==6&&!restart)||(width==4&&bits>=6&&bits<=8&&restart==64)))
            throw std::runtime_error("unsupported trellis");
        int block=restart?restart:k;
        stride=((16+(block/width-1)*bits)*(k/block)+7)/8;
        if(restart)stride=(stride+15)&~15;
        scale=spec.at("codebook").at("scale");
        for(int i=0;i<4;++i)offsets[i]=spec.at("codebook").at("offsets").at(i);
    }
    void unpack(const uint8_t *p,int8_t *out)const{
        int block=restart?restart:k;
        for(int b=0;b<k;b+=block){
            int start=(b/block)*(16+(block/width-1)*bits);
            for(int i=0;i<block;i+=width){
                int bit=start+(block-width-i)/width*bits;
                auto q=p+bit/8;
                uint32_t state=q[0]|(q[1]<<8);
                if(bit%8)state|=q[2]<<16;
                uint32_t w=levels((state>>(bit%8))&65535);
                for(int j=0;j<width;j++)out[b+i+j]=int(w>>(8*j)&255)-54;
            }
        }
    }
};
