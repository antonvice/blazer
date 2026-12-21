// Preserve the same BF16 boundaries and nonlinearities as the ordinary decoder.
#define LAB_PACKED_ROTATION 1
#include "trellis.metal"

kernel void conv2(device float *p,device const float4 *w,device float3 *state,device float3 *second,ID){
    float4 a=float4(state[i],bf(p[i]));
    float4 b=float4(a.yzw,bf(p[i+12352]));
    p[i]=bf(silu(dot(a,w[i])));
    p[i+12352]=bf(silu(dot(b,w[i])));
    state[i]=a.yzw;
    second[i]=b.yzw;
}

kernel void gate2(device const float *p,device const float *norm,device float *out,TG){
    threadgroup float partial[4];
    uint l=i%32,j=t*128+i;
    float o=out[j],sum=simd_sum(o*o);
    if(!l)partial[i/32]=sum;
    SYNC;
    float inv=rsqrt(simd_sum(l<4?partial[l]:0.f)/128+1e-6f);
    {
    #pragma clang fp reassociate(off)
    float x=bf(p[t/32*12352+8192+j%4096]);
    float a=1/(1+fast::exp(-abs(x)));
    out[j]=bf(((inv*norm[i])*x)*o*(x<0?1-a:a));
    }
}

kernel void compactBest(device const float *logits,device uint *token,device const uint *ids,constant uint &n,TG){
    threadgroup float maxima[16];
    threadgroup uint winners[16];
    float val=-INFINITY; uint id=~0u;
    for(uint j=i;j<n;j+=512){
        float x=logits[j];
        if(x>val||(x==val&&ids[j]<id)){val=x;id=ids[j];}
    }
    float peak=simd_max(val);
    id=simd_min(peak==val?id:~0u);
    if(i%32==0){maxima[i/32]=peak;winners[i/32]=id;}
    SYNC;
    if(i<32){
        peak=simd_max(i<16?maxima[i]:-INFINITY);
        id=simd_min(i<16&&maxima[i]==peak?winners[i]:~0u);
        if(!i)*token=id;
    }
}
