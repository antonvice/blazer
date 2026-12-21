#include <metal_stdlib>
using namespace metal;
// Qwen3.5-4B-S. Preserve BF16 boundaries, FP32 recurrent state and accumulation.
inline float bf(float x){return float(bfloat(x));}
inline float silu(float x){
    float a=1/(1+fast::exp(-abs(x)));
    return x*(x<0 ? 1-a : a);
}
#define ID uint i [[thread_position_in_grid]]
#define TG uint t [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]]
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
kernel void lookup(device const bfloat *table,device float *x,constant uint *ids,ID){
    x[i]=float(table[ids[i/2560]*2560+i%2560]);
}
kernel void residual(device float *x,device const float *y,ID){x[i]=bf(x[i]+bf(y[i]));}
kernel void swiglu(device const float *u,device float *y,ID){
    int j=i+i/9216*9216;
    y[i]=bf(bf(u[j])*bf(silu(bf(u[j+9216]))));
}
kernel void rms(device const float *x,device const float *w,device float *y,TG){
    // Match the reference's contiguous four-element RMS reduction tree.
    threadgroup float a[32];
    float s=0;
    uint first=t*2560+i*4;
    if(i<640)for(uint j=0;j<4;j++){float v=x[first+j];s+=v*v;}
    s=simd_sum(s);
    if(i%32==0)a[i/32]=s;
    SYNC;
    float r=rsqrt(simd_sum(a[i%32])/2560+1e-6f);
    if(i<640)for(uint j=0;j<4;j++)y[first+j]=bf(bf(x[first+j]*r)*bf(1+w[i*4+j]));
}

#ifdef LAB_PACKED_ROTATION
#include "trellis_rotate.h"
#else
// One group per token. Fuse signs and the small orthogonal factor before Walsh-Hadamard.
kernel void rotateQ(device const float *x,device const int *signs,device const float *mix,
    device char *q,device float2 *meta,constant uint &k,constant float4 &offset,TG){
    threadgroup float a[4096],partial[16];
    uint h=k&(-k),d=k/h;
    float v[18],peak=0;
    for(uint m=0;m<d;m++){
        for(uint j=i;j<h;j+=512){
            float s=0;
            for(uint z=0;z<d;z++)s=fma(x[t*k+j*d+z]*signs[j*d+z],mix[m*d+z],s);
            for(ushort b=1;b<32;b*=2){
                float p=simd_shuffle_xor(s,b);
                s=(j&b)?p-s:p+s;
            }
            a[j]=s;
        }
        SYNC;
        for(uint b=32;b<h;b*=2){
            for(uint j=i;j<h/2;j+=512){
                uint l=j+(j&~(b-1));
                float p=a[l],r=a[l+b];a[l]=p+r;a[l+b]=p-r;
            }
            SYNC;
        }
        for(uint j=i;j<h;j+=512){
            float z=bf(a[j]*rsqrt(float(h)));
            v[(j/512)*d+m]=z;
            peak=max(peak,abs(z));
        }
        SYNC;
    }
    peak=simd_max(peak);
    if(!(i%32))partial[i/32]=peak;
    SYNC;
    peak=simd_max(i%32<16?partial[i%32]:0.f);
    float scale=peak>0?precise::divide(peak,127.f):1.f;
    // Uzu reduces the four integer column groups before applying codebook offsets.
    threadgroup int4 groups[16];
    int4 sum=0;
    for(uint j=0;j<k/512;j++){
        uint z=(j/d*512+i)*d+j%d;
        char val=char(clamp(round(v[j]/scale),-127.f,127.f));
        q[t*k+z]=val;
        sum[z%4]+=int(val);
    }
    sum=simd_sum(sum);
    if(!(i%32))groups[i/32]=sum;
    SYNC;
    sum=simd_sum(i%32<16?groups[i%32]:int4(0));
    if(i==0)meta[t]=float2(scale,dot(float4(sum),offset));
}

#endif

// The two Uzu prefill epilogues associate scales differently before BF16 rounding.
inline float scaled(float v,float level,float2 meta,float scale,bool reduce){
    #pragma clang fp reassociate(off)
    float d=fma(v,level,meta.y);
    return reduce?(d*meta.x)*scale:d*(scale*meta.x);
}
// Split long rows across SIMD groups. Each 8x8 weight tile serves up to 32 tokens.
template<int tiles, bool partial>
inline void mm(device const char *w,device const char *x,device const float *scales,
    device const float2 *meta,device float *y,constant uint &k,constant float &level,
    constant uint &n,constant uint &count,uint parts,uint i,bool reduce=false){
    uint l=i%32,r=((l/4)&4)+((l/2)%4),c=((l/4)&2)*2+(l%2)*2;
    uint step=k/parts, start=(i/32%parts)*step;
    uint row=i/32/parts*8+r;
    simdgroup_float8x8 acc[tiles];
    for(int p=0;p<tiles;p++)acc[p]=make_filled_simdgroup_matrix<float,8>(0);
    for(uint j=start;j<start+step;j+=8){
        simdgroup_half8x8 a,b;
        for(int z=0;z<2;z++)a.thread_elements()[z]=half(w[row*k+j+c+z]);
        for(uint p=0;p<tiles;p++){
            for(int z=0;z<2;z++)b.thread_elements()[z]=half(x[min(8*p+c+z,count-1)*k+j+r]);
            simdgroup_multiply_accumulate(acc[p],a,b,acc[p]);
        }
    }
    for(uint p=0;p<tiles;p++)for(uint z=0;z<2;z++){
        uint tok=8*p+c+z;
        if(tok>=count)continue;
        float v=acc[p].thread_elements()[z];
        if(partial)y[(i/32%parts*count+tok)*n+row]=v;
        else y[tok*n+row]=scaled(v,level,meta[tok],scales[row],reduce);
    }
}
kernel void prefill(device const char *w,device const char *x,device const float *scales,
    device const float2 *meta,device float *y,constant uint &k,constant float &level,
    constant uint &n,constant uint &count,constant uint &reduce,ID){
    if(count>16)mm<4,false>(w,x,scales,meta,y,k,level,n,count,1,i,reduce);
    else mm<2,false>(w,x,scales,meta,y,k,level,n,count,1,i,reduce);
}
kernel void splitK(device const char *w,device const char *x,device const float *scales,
    device const float2 *meta,device float *y,constant uint &k,constant float &level,
    constant uint &n,constant uint &count,constant uint &parts,ID){
    if(count>16)mm<4,true>(w,x,scales,meta,y,k,level,n,count,parts,i);
    else if(count>8)mm<2,true>(w,x,scales,meta,y,k,level,n,count,parts,i);
    else mm<1,true>(w,x,scales,meta,y,k,level,n,count,parts,i);
}
kernel void combine(device const float *v,device const float *scales,device const float2 *meta,
    device float *y,constant uint &n,constant uint &count,constant float &level,constant uint &parts,constant uint &reduce,ID){
    float dot=0;
    for(uint j=0;j<parts;j++)dot+=v[j*n*count+i];
    y[i]=scaled(dot,level,meta[i/n],scales[i%n],reduce);
}
kernel void conv(device float *p,device const float4 *w,device float3 *state,constant uint &count,ID){
    float3 h=state[i];
    for(uint t=0;t<count;t++){
        uint j=t*12352+i;
        float4 v=float4(h,bf(p[j]));
        p[j]=bf(silu(dot(v,w[i])));
        h=v.yzw;
    }
    state[i]=h;
}
template<bool prefill> inline void update(device const float *p,device const float *logA,device const float *bias,
    device const float *norm,device float *state,device float *y,constant uint &count,uint t,uint i,threadgroup float *o,threadgroup float *partial){
    uint l=i%32;
    for(uint u=0;u<count;u++){
        device const float *v=p+u*12352;
        float4 q,k;
        for(uint j=0;j<4;j++){
            uint z=t/2*128+l+j*32;
            q[j]=v[z]; k[j]=v[z+2048];
        }
        float qi=rsqrt(simd_sum(dot(q,q))+1e-6f)*rsqrt(128.f);
        float ki=rsqrt(simd_sum(dot(k,k))+1e-6f);
        // Match contiguous groups of four for prefill. Normalization uses strided lanes.
        if(prefill){
            float4 qq,kk;
            for(uint j=0;j<4;j++){
                uint z=t/2*128+4*l+j;
                qq[j]=v[z];kk[j]=v[z+2048];
            }
            q=qq;k=kk;
        }
        q*=qi;k*=ki;
        float qk=simd_sum(dot(q,k));
        float beta=1/(1+fast::exp(-bf(v[12288+t])));
        float raw=bf(v[12320+t])+bias[t];
        float decay=fast::exp(-fast::exp(logA[t])*(raw>20.f?raw:fast::log(1+fast::exp(raw))));
        for(uint b=i/32;b<128;b+=16){
            uint base=(t*128+b)*128;
            float v0=v[4096+t*128+b];
            if(prefill){
                device float4 *p4=(device float4 *)(state+base);
                float4 s=p4[l]*decay;
                s+=k*(beta*(v0-simd_sum(dot(s,k))));
                p4[l]=s;
                float value=simd_sum(dot(s,q));
                if(!l)o[b]=bf(value);
            }else{
                float4 s;
                for(uint j=0;j<4;j++)s[j]=state[base+l+j*32];
                float d=beta*(v0-decay*simd_sum(dot(s,k)));
                float value=decay*simd_sum(dot(s,q))+d*qk;
                if(!l)o[b]=value;
                s=decay*s+d*k;
                for(uint j=0;j<4;j++)state[base+l+j*32]=s[j];
            }
        }
        SYNC;
        if(i<128){
            float z=simd_sum(o[i]*o[i]);
            if(!l)partial[i/32]=z;
        }
        SYNC;
        if(i<128){
            float inv=rsqrt(simd_sum(l<4?partial[l]:0.f)/128+1e-6f);
            uint b=t*128+i;
            if(prefill)y[u*4096+b]=bf(o[i]*inv*norm[i]*silu(bf(v[8192+b])));
            else{
                // Preserve FP32 association up to the single BF16 rounding.
                #pragma clang fp reassociate(off)
                float x=bf(v[8192+b]);
                float a=1/(1+fast::exp(-abs(x)));
                float scale=inv*norm[i];
                float gate=scale*x;
                float value=gate*o[i];
                y[b]=bf(value*(x<0?1-a:a));
            }
        }
        SYNC;
    }
}
kernel void delta(device const float *p,device const float *logA,device const float *bias,
    device const float *norm,device float *state,device float *y,constant uint &count,constant uint &prefill,TG){
    threadgroup float o[128],partial[4];
    if(prefill)update<true>(p,logA,bias,norm,state,y,count,t,i,o,partial);
    else update<false>(p,logA,bias,norm,state,y,count,t,i,o,partial);
}
// One SIMD group normalizes and rotates one Q or K head. K and V are cached together.
kernel void prepare(device const float *p,device const float *wq,device const float *wk,
    device float *queries,device float *cache,constant uint &pos,ID){
    uint t=i/(32*20),h=i/32%20,l=i%32;
    uint idx=t*10240+h*256+l;
    float a[8],s=0;
    for(int j=0;j<8;j++){a[j]=bf(p[idx+j*32]);s+=a[j]*a[j];}
    float inv=rsqrt(simd_sum(s)/256+1e-6f);
    for(int j=0;j<8;j++)a[j]=bf(bf(a[j]*inv)*bf(1+(h<16?wq:wk)[l+j*32]));
    float cs,sn=precise::sincos(float(pos+t)*pow(1e7f,-float(l)/32),cs);
    float x=a[0];
    a[0]=bf(x*cs-a[1]*sn); a[1]=bf(x*sn+a[1]*cs);
    for(int j=0;j<8;j++){
        if(h<16)queries[t*4096+h*256+l+j*32]=a[j];
        else{
            uint z=(pos+t)*2048+(h-16)*256+l+j*32;
            cache[z]=a[j]; cache[z+1024]=bf(p[idx+1024+j*32]);
        }
    }
}
kernel void attention(device const float *p,device const float *q,device const float *cache,
    device float *out,constant uint &pos,ID){
    uint t=i/512,h=i/32%16,l=i%32,b=t*4096+h*256+l;
    float s[8]={},den=0,peak=-INFINITY;
    for(uint z=0;z<=pos+t;z++){
        uint j=z*2048+h/4*256+l;
        float dotp=0;
        for(int m=0;m<8;m++)dotp+=q[b+32*m]*cache[j+32*m];
        float score=simd_sum(dotp)/16, next=max(peak,score);
        float r=exp(peak-next),a=exp(score-next);
        for(int m=0;m<8;m++)s[m]=r*s[m]+a*cache[j+1024+32*m];
        den=r*den+a; peak=next;
    }
    for(int m=0;m<8;m++){
        float gate=bf(p[t*10240+6144+h*256+l+32*m]);
        out[b+32*m]=bf((s[m]/den)/(1+exp(-gate)));
    }
}
kernel void best(device const float *logits,device uint *token,TG){
    threadgroup float maxima[16];
    threadgroup uint ids[16];
    float val=-INFINITY; uint id=~0u;
    for(uint j=i;j<248320;j+=512){
        float x=bf(logits[j]);
        if(x>val){val=x;id=j;}
    }
    float peak=simd_max(val);
    id=simd_min(peak==val?id:~0u);
    if(i%32==0){maxima[i/32]=peak;ids[i/32]=id;}
    SYNC;
    if(i<32){
        peak=simd_max(i<16?maxima[i]:-INFINITY);
        id=simd_min(i<16&&maxima[i]==peak?ids[i]:~0u);
        if(i==0)*token=id;
    }
}

#ifdef LAB_PACKED_ROTATION
// Keep token order within each independent state row. Prepare the shared
// coefficients once per token and pair of value heads before updating rows.
kernel void coefficients(device float *p,device const float *logA,device const float *bias,ID){
    uint l=i%32,h=i/32%16;
    device float *v=p+(i/512)*12352;
    uint j=h*128+l;
    float4 q,k;
    for(uint z=0;z<4;z++){q[z]=v[j+z*32];k[z]=v[j+2048+z*32];}
    q*=rsqrt(simd_sum(dot(q,q))+1e-6f)*rsqrt(128.f);
    k*=rsqrt(simd_sum(dot(k,k))+1e-6f);
    for(uint z=0;z<4;z++){v[j+z*32]=q[z];v[j+2048+z*32]=k[z];}
    if(l<2){
        uint t=h*2+l;
        float raw=bf(v[12320+t])+bias[t];
        v[12288+t]=1/(1+fast::exp(-bf(v[12288+t])));
        v[12320+t]=fast::exp(-fast::exp(logA[t])*(raw>20.f?raw:fast::log(1+fast::exp(raw))));
    }
}

kernel void recurrentGate(device const float *p,device const float *norm,device float *out,TG){
    threadgroup float partial[4];
    uint l=i%32,j=t*128+i;
    float value=bf(out[j]),sum=simd_sum(value*value);
    if(!l)partial[i/32]=sum;
    SYNC;
    float inv=rsqrt(simd_sum(l<4?partial[l]:0.f)/128+1e-6f);
    out[j]=bf(value*inv*norm[i]*silu(bf(p[t/32*12352+8192+j%4096])));
}
#endif
