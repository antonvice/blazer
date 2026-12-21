#include <metal_stdlib>
using namespace metal;
inline float bf(float x){return float(bfloat(x));}
#define ID uint i [[thread_position_in_grid]]
// M4 QTIP attention. Rotation signs follow Uzu 0.7.5 kv_layout.rs.
struct Head { char x[256]; float scale; };
constant uint signs256[8]={0x9e3779b9,0x85ebca6b,0xc2b2ae35,0x27d4eb2f,
                            0x165667b1,0xbf58476d,0x94d049bb,0xd6e8feb8};
inline float sign256(int j,uint lane){return (signs256[j]>>lane)&1?-1.f:1.f;}
inline void had256(thread float *v,uint lane){
    for(int b=1;b<8;b*=2)for(int j=0;j<8;j++)if(!(j&b)){
        float x=v[j],y=v[j+b];v[j]=x+y;v[j+b]=x-y;
    }
    for(ushort b=1;b<32;b*=2)for(int j=0;j<8;j++){
        float p=simd_shuffle_xor(v[j],b);
        v[j]=(lane&b)?p-v[j]:p+v[j];
    }
    for(int j=0;j<8;j++)v[j]*=.0625f;
}
inline void kv8(device Head &dst,thread float *v,uint lane){
    for(int j=0;j<8;j++)v[j]*=sign256(j,lane);
    had256(v,lane);
    float peak=0;
    for(int j=0;j<8;j++)peak=max(peak,abs(v[j]));
    peak=simd_max(peak);
    float scale=peak>0?bf(precise::divide(peak,127.f)):1.f;
    if(!lane)dst.scale=scale;
    for(int j=0;j<8;j++)dst.x[j*32+lane]=char(clamp(rint(precise::divide(v[j],scale)),-127.f,127.f));
}
// One SIMD group normalizes and rotates one Q or K head. K and V are cached together.
kernel void prepare(device const float *p,device const float *wq,device const float *wk,
    device Head *queries,device Head *cache,constant uint &pos,constant float *freq,ID){
    uint t=i/(32*20),h=i/32%20,l=i%32;
    uint idx=t*10240+h*256+l;
    float a[8],s=0;
    for(int j=0;j<8;j++){
        float v=bf(p[idx-l+l*4+(j/4)*128+j%4]);
        s+=v*v;
        a[j]=bf(p[idx+j*32]);
    }
    float inv=rsqrt(simd_sum(s)/256+1e-6f);
    for(int j=0;j<8;j++)a[j]=bf(bf(a[j]*inv)*bf(1+(h<16?wq:wk)[l+j*32]));
    float cs,sn=precise::sincos(float(pos+t)*freq[l],cs);
    float x=a[0];
    a[0]=bf(fma(-a[1],sn,x*cs)); a[1]=bf(fma(x,sn,a[1]*cs));
    if(h<16)kv8(queries[t*16+h],a,l);
    else{
        uint row=(pos+t)*8+h-16;
        kv8(cache[row],a,l);
        for(int j=0;j<8;j++)a[j]=bf(p[idx+1024+j*32]);
        kv8(cache[row+4],a,l);
    }
}
// Four keys per SIMD group. Eight lanes share each signed dot.
kernel void attention(device const float *p,device const Head *q,device const Head *cache,
    device float *out,constant uint &pos,ID){
    uint t=i/512,h=i/32%16,l=i%32,b=t*4096+h*256+l;
    device const Head &query=q[t*16+h];
    float qs=query.scale*(M_LOG2E_F/16);
    // Accumulate two contiguous vectors per lane before the inverse rotation.
    float4 v0=0,v1=0;
    float s[8]={},den=0,peak=-INFINITY;
    for(uint z=0;z<=pos+t;z+=4){
        uint j=z+l/8;
        device const Head &key=cache[min(j,pos+t)*8+h/4];
        float d=0;
        for(int m=0;m<8;m++){
            uint c=m*32+(l%8)*4;
            d+=dot(float4(*(device const char4*)(query.x+c)),float4(*(device const char4*)(key.x+c)));
        }
        for(ushort a=1;a<8;a*=2)d+=simd_shuffle_xor(d,a);
        float score=j<=pos+t?d*qs*key.scale:-INFINITY;
        float next=max(peak,simd_max(score)),r=den>0?fast::exp2(peak-next):0;
        float weight=fast::exp2(score-next);
        den=r*den+simd_sum(weight)*.125f;
        weight*=cache[min(j,pos+t)*8+h/4+4].scale;
        v0*=r;v1*=r;
        for(uint k=0;k<4;k++){
            auto v=(device const char4*)cache[min(z+k,pos+t)*8+h/4+4].x;
            float a=simd_shuffle(weight,ushort(8*k));
            v0+=a*float4(v[l]);
            v1+=a*float4(v[l+32]);
        }
        peak=next;
    }
    float inv=den>0?1.f/den:0.f;
    v0*=inv;v1*=inv;
    for(int m=0;m<8;m++)s[m]=simd_shuffle(m<4?v0:v1,ushort(m%4*8+l/4))[l%4];
    had256(s,l);
    for(int m=0;m<8;m++){
        float gate=bf(p[t*10240+6144+h*256+l+32*m]);
        out[b+32*m]=bf(bf(s[m]*sign256(m,l))/(1+exp(-gate)));
    }
}
// One threadgroup per decode head. Uzu rounds each normalized split to BF16
// before weighting it by its share of the full softmax (M4, 10 GPU cores).
kernel void splitAttention(device const float *p,device const Head *q,device const Head *cache,
    device float *out,constant uint &pos,uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]){
    threadgroup bfloat means[20*256];
    threadgroup float peaks[20],sums[20];
    uint l=tid%32,g=tid/32,blocks=pos/32+1,parts=min(blocks,20u);
    float scale=q[h].scale*(M_LOG2E_F/16),peak=-INFINITY,den=0;
    float4 lo=0,hi=0;
    for(uint block=g*blocks/parts;block<(g+1)*blocks/parts;block++){
        uint base=block*32;
        float4 dots=0,vs;
        for(int c=l%4;c<64;c+=4){
            float4 x=float4(((device const char4*)q[h].x)[c]);
            for(int j=0;j<4;j++){
                uint row=min(base+l/4+8*j,pos)*8+h/4;
                dots[j]+=dot(x,float4(((device const char4*)cache[row].x)[c]));
            }
        }
        for(ushort d=1;d<4;d*=2)dots+=simd_shuffle_xor(dots,d);
        for(int j=0;j<4;j++){
            uint t=base+l/4+8*j,row=min(t,pos)*8+h/4;
            dots[j]=t<=pos?dots[j]*scale*cache[row].scale:-INFINITY;
            vs[j]=t<=pos?cache[row+4].scale:0;
        }
        float next=max(peak,simd_max(max(max(dots.x,dots.y),max(dots.z,dots.w))));
        float r=den>0?fast::exp2(peak-next):0;
        float4 w=fast::exp2(dots-next);
        den=den*r+simd_sum(w.x+w.y+w.z+w.w)*.25f;
        w*=vs;lo*=r;hi*=r;
        for(int k=0;k<32;k++){
            float a=simd_shuffle(w[k/8],ushort(k%8*4));
            auto v=(device const char4*)cache[min(base+k,pos)*8+h/4+4].x;
            lo+=a*float4(v[l]);hi+=a*float4(v[l+32]);
        }
        peak=next;
    }
    if(!l){peaks[g]=peak;sums[g]=den;}
    float inv=den>0?1.f/den:0;
    auto v=(threadgroup bfloat4*)(means+g*256);
    v[l]=bfloat4(lo*inv);v[l+32]=bfloat4(hi*inv);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Materialize FP32 means before the butterfly to keep division in place.
    threadgroup float finalMean[256];
    if(g)return;
    float top=simd_max(l<parts?peaks[l]:-INFINITY),total=0,s[8]={};
    for(uint j=0;j<parts;j++){
        float w=fast::exp2(peaks[j]-top)*sums[j];
        total+=w;
        for(int m=0;m<8;m++)s[m]+=w*float(means[j*256+32*m+l]);
    }
    for(int m=0;m<8;m++)finalMean[m*32+l]=s[m]/total;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(int m=0;m<8;m++)s[m]=finalMean[m*32+l];
    had256(s,l);
    for(int m=0;m<8;m++){
        uint c=h*256+l+32*m;
        out[c]=bf(bf(s[m]*sign256(m,l))/(1+exp(-bf(p[6144+c]))));
    }
}
// Long prompts take a different rounding path, including the first tile.
// Eight causal queries per SIMD group. The query scale is folded into FP16
// before MMA, and the two 128-channel dot products are summed in FP32.
kernel void matrixAttention(device const float *p,device const Head *q,device const Head *cache,
    device float *out,constant uint &pos,constant uint &n,ID){
    threadgroup float result[8*256];
    uint h=i/32%16,tile=i/512*8,l=i%32,r=(l/4&4)+l/2%4,c=(l/4&2)*2+l%2*2;
    uint t=min(tile+r,n-1),last=pos+n-1;
    device const Head &query=q[t*16+h];
    float qs=query.scale*(M_LOG2E_F/16),den=0,peak=-INFINITY;
    simdgroup_float8x8 y[32];
    for(int m=0;m<32;m++)y[m]=make_filled_simdgroup_matrix<float,8>(0);
    for(uint b=0;b<=min(last,pos+tile+7);b+=32){
        simdgroup_float8x8 score[4];
        for(int j=0;j<4;j++)score[j]=make_filled_simdgroup_matrix<float,8>(0);
        for(int slice=0;slice<256;slice+=128){
            simdgroup_float8x8 part[4];
            for(int j=0;j<4;j++)part[j]=make_filled_simdgroup_matrix<float,8>(0);
            for(int d=slice;d<slice+128;d+=8){
                simdgroup_half8x8 x,k;
                for(int z=0;z<2;z++)x.thread_elements()[z]=half(float(query.x[d+c+z])*qs);
                for(int j=0;j<4;j++){
                    for(int z=0;z<2;z++)
                        k.thread_elements()[z]=half(cache[min(b+8*j+c+z,last)*8+h/4].x[d+r]);
                    simdgroup_multiply_accumulate(part[j],x,k,part[j]);
                }
            }
            for(int j=0;j<4;j++)for(int z=0;z<2;z++)
                score[j].thread_elements()[z]+=part[j].thread_elements()[z];
        }
        float top=-INFINITY;
        for(int j=0;j<4;j++)for(int z=0;z<2;z++){
            uint u=b+8*j+c+z;
            float v=u<=pos+t?score[j].thread_elements()[z]*cache[min(u,last)*8+h/4].scale:-INFINITY;
            score[j].thread_elements()[z]=v;
            top=max(top,v);
        }
        top=max(top,simd_shuffle_xor(top,1));top=max(top,simd_shuffle_xor(top,8));
        top=max(top,peak);
        float rescale=den>0?fast::exp2(peak-top):0,sum=0;
        peak=top;
        for(int j=0;j<4;j++)for(int z=0;z<2;z++){
            float w=fast::exp2(score[j].thread_elements()[z]-top);
            sum+=w;
            score[j].thread_elements()[z]=w*cache[min(b+8*j+c+z,last)*8+h/4+4].scale;
        }
        // Preserve the reference FMA order across 32-key blocks.
        sum+=simd_shuffle_xor(sum,1);
        float other=simd_shuffle_xor(sum,8);
        den=fma(den,rescale,sum)+other;
        for(int m=0;m<32;m++){
            for(int z=0;z<2;z++)y[m].thread_elements()[z]*=rescale;
            for(int j=0;j<4;j++){
                simdgroup_half8x8 v;
                device const Head &value=cache[min(b+8*j+r,last)*8+h/4+4];
                for(int z=0;z<2;z++)v.thread_elements()[z]=half(value.x[8*m+c+z]);
                simdgroup_multiply_accumulate(y[m],score[j],v,y[m]);
            }
        }
    }
    threadgroup float weighted[2048];
    // All columns use the weight written by column zero in the combine pass.
    float weight=simd_shuffle(den,ushort(l & ~9u));
    float inv=den>0?1.f/den:0;
    for(int m=0;m<32;m++)for(int z=0;z<2;z++)
        weighted[r*256+8*m+c+z]=weight*bf(y[m].thread_elements()[z]*inv);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(int m=0;m<32;m++)for(int z=0;z<2;z++)
        result[r*256+8*m+c+z]=weighted[r*256+8*m+c+z]/weight;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for(uint u=0;u<8&&tile+u<n;u++){
        float s[8];
        for(int j=0;j<8;j++)s[j]=result[u*256+j*32+l];
        had256(s,l);
        for(int j=0;j<8;j++){
            uint d=h*256+j*32+l;
            float gate=bf(p[(tile+u)*10240+6144+d]);
            out[(tile+u)*4096+d]=bf(bf(s[j]*sign256(j,l))/(1+exp(-gate)));
        }
    }
}
