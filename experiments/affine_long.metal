#include <metal_stdlib>
using namespace metal;
inline float bf(float x){return float(bfloat(x));}

// The target already rounds Q, K and V to BF16. Pack K transposed and
// V row-major in blocks of 32 positions shared by four query heads.
kernel void appendKV(device const float *p,device const float *wq,device const float *wk,
    device float *queries,device bfloat *cache,constant uint &pos,uint i [[thread_position_in_grid]]){
    uint t=i/640,h=i/32%20,l=i%32,idx=t*10240+h*256+l;
    float a[8],s=0;
    for(int j=0;j<8;j++){a[j]=bf(p[idx+j*32]);s+=a[j]*a[j];}
    float inv=rsqrt(simd_sum(s)/256+1e-6f);
    for(int j=0;j<8;j++)a[j]=bf(bf(a[j]*inv)*bf(1+(h<16?wq:wk)[l+j*32]));
    float cs,sn=precise::sincos(float(pos+t)*pow(1e7f,-float(l)/32),cs);
    float x=a[0];
    a[0]=bf(x*cs-a[1]*sn);a[1]=bf(x*sn+a[1]*cs);
    for(int j=0;j<8;j++){
        uint d=l+32*j;
        if(h<16)queries[t*4096+h*256+d]=a[j];
        else{
            uint z=pos+t,base=(z/32*4+h-16)*16384;
            cache[base+d*32+z%32]=bfloat(a[j]);
            cache[base+8192+(z%32)*256+d]=bfloat(p[idx+1024+j*32]);
        }
    }
}

kernel void causal(device float *scores,constant uint &width,constant uint &pos,
    uint row [[threadgroup_position_in_grid]],uint i [[thread_index_in_threadgroup]]){
    threadgroup float partial[8];
    device float *p=scores+row*width;
    uint valid=pos+row/16+1,l=i%32;
    float top=-INFINITY;
    for(uint j=i;j<valid;j+=256)top=max(top,p[j]);
    top=simd_max(top);
    if(!l)partial[i/32]=top;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    top=simd_max(l<8?partial[l]:-INFINITY);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total=0;
    for(uint j=i;j<width;j+=256){
        float v=j<valid?fast::exp2((p[j]-top)*(M_LOG2E_F/16)):0;
        p[j]=v;total+=v;
    }
    total=simd_sum(total);
    if(!l)partial[i/32]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=1/simd_sum(l<8?partial[l]:0.f);
    for(uint j=i;j<width;j+=256)p[j]*=inv;
}

inline float gate(float v,float g){return bf(v/(1+exp(-bf(g))));}
kernel void gateAttention(device const float *p,device float *out,uint i [[thread_position_in_grid]]){
    out[i]=gate(out[i],p[i/4096*10240+6144+i%4096]);
}

// Parallel online softmax for the final draft position and 1-2 target
// positions. Each SIMD group owns a different subset of complete KV blocks.
kernel void splitKV(device const float *p,device const float *q,device const bfloat *kv,
    device float *out,constant uint &pos,uint row [[threadgroup_position_in_grid]],
    uint i [[thread_index_in_threadgroup]]){
    threadgroup float sums[16],peaks[16],part[16*256];
    uint l=i%32,g=i/32,h=row%16,t=row/16;
    float4 lo=0,hi=0;
    float peak=-INFINITY,den=0;
    // K lanes read adjacent keys. For V the same lanes switch to
    // consecutive channels and exchange weights inside the SIMD group.
    for(uint block=g;block<=(pos+t)/32;block+=16){
        uint base=(block*4+h/4)*16384;
        float s=0;
        for(uint j=0;j<256;j++)s+=q[row*256+j]*float(kv[base+j*32+l]);
        s=block*32+l<=pos+t?s*(M_LOG2E_F/16):-INFINITY;
        float top=max(peak,simd_max(s)),r=fast::exp2(peak-top),w=fast::exp2(s-top);
        lo*=r;hi*=r;
        for(ushort j=0;j<32;j++){
            float f=simd_shuffle(w,j);
            device const bfloat4 *v=(device const bfloat4*)(kv+base+8192+j*256);
            lo+=f*float4(v[l]);hi+=f*float4(v[l+32]);
        }
        den=r*den+simd_sum(w);peak=top;
    }
    if(!l){sums[g]=den;peaks[g]=peak;}
    threadgroup float4 *dst=(threadgroup float4*)(part+g*256);
    dst[l]=lo;dst[l+32]=hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(i<256){
        float top=simd_max(l<16?peaks[l]:-INFINITY),u=0,d=0;
        for(uint j=0;j<16;j++){
            float f=fast::exp2(peaks[j]-top);
            u+=part[j*256+i]*f;d+=sums[j]*f;
        }
        out[row*256+i]=gate(u/d,p[t*10240+6144+h*256+i]);
    }
}
