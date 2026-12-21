#pragma once
#include <sys/sysctl.h>
extern "C" int sme_bytes();
extern "C" void sme_prompt(const int8_t*,const int8_t*,int*,int,int);
inline bool hasSME(){
    int support=0;size_t len=sizeof(support);
    return !sysctlbyname("hw.optional.arm.FEAT_SME",&support,&len,nullptr,0)&&support&&sme_bytes()==64;
}
// One streaming vector holds four adjacent input bytes for each of 16 rows.
inline void pack16(const int8_t *src,int8_t *dst,int k,int count=16){
    for(int j=0;j<k;j+=4)for(int i=0;i<count;i++)
        memcpy(dst+16*j+i*4,src+i*k+j,4);
}
