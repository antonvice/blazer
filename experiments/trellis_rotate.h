// Transform 32 adjacent values, transpose once through padded storage, then
// finish the high bits with lane shuffles and (for 4096) register butterflies.
template<uint H,uint D,uint cols>
inline void rotate(device const float *x,device const int *signs,device const float *mix,
    device char *q,device float2 *meta,float4 offset,uint i,threadgroup float *a,
    threadgroup float *partial,threadgroup int4 *groups){
    constexpr uint rows=H/512,high=H==512?16:32,pitch=H+H/32;
    float src[rows][D],v[rows][D],peak=0;
    for(uint p=0;p<rows;p++)for(uint z=0;z<D;z++){
        uint j=(i+p*512)*D+z;
        src[p][z]=x[j]*signs[j];
    }
    for(uint m=0;m<D;m+=cols){
        for(uint p=0;p<rows;p++)for(uint c=0;c<cols;c++){
            float s=0;
            for(uint z=0;z<D;z++)s=fma(src[p][z],mix[(m+c)*D+z],s);
            for(ushort b=1;b<32;b*=2){
                float u=simd_shuffle_xor(s,b);
                s=(i&b)?u-s:u+s;
            }
            uint j=i+512*p;
            a[c*pitch+j+j/32]=s;
        }
        SYNC;
        for(uint c=0;c<cols;c++){
            float col[rows];
            for(uint p=0;p<rows;p++){
                uint j=(i%high)*32+i/high+(p%2)*16+(p/2)*1024;
                float s=a[c*pitch+j+j/32];
                for(ushort b=1;b<high;b*=2){
                    float u=simd_shuffle_xor(s,b);
                    s=(i&b)?u-s:u+s;
                }
                col[p]=s;
            }
            for(uint b=2;b<rows;b*=2)for(uint p=0;p<rows;p++)if(!(p&b)){
                float l=col[p],r=col[p+b];
                col[p]=l+r;col[p+b]=l-r;
            }
            for(uint p=0;p<rows;p++){
                float value=bf(col[p]*rsqrt(float(H)));
                v[p][m+c]=value;
                peak=max(peak,abs(value));
            }
        }
        SYNC;
    }
    peak=simd_max(peak);
    if(!(i%32))partial[i/32]=peak;
    SYNC;
    peak=simd_max(i%32<16?partial[i%32]:0.f);
    float scale=peak>0?precise::divide(peak,127.f):1.f;
    int4 sum=0;
    for(uint p=0;p<rows;p++)for(uint m=0;m<D;m++){
        uint j=(i%high)*32+i/high+(p%2)*16+(p/2)*1024;
        uint z=j*D+m;
        char val=char(clamp(round(v[p][m]/scale),-127.f,127.f));
        q[z]=val;
        sum[z%4]+=int(val);
    }
    sum=simd_sum(sum);
    if(!(i%32))groups[i/32]=sum;
    SYNC;
    sum=simd_sum(i%32<16?groups[i%32]:int4(0));
    if(!i)*meta=float2(scale,dot(float4(sum),offset));
}
kernel void rotateQ(device const float *x,device const int *signs,device const float *mix,
    device char *q,device float2 *meta,constant uint &k,constant float4 &offset,TG){
    threadgroup float a[4224],partial[16];
    threadgroup int4 groups[16];
    if(k==2560)rotate<512,5,5>(x+t*k,signs,mix,q+t*k,meta+t,offset,i,a,partial,groups);
    if(k==4096)rotate<4096,1,1>(x+t*k,signs,mix,q+t*k,meta+t,offset,i,a,partial,groups);
    if(k==9216)rotate<1024,9,3>(x+t*k,signs,mix,q+t*k,meta+t,offset,i,a,partial,groups);
}

// Evaluate SiLU once per possible BF16 gate with the same fast math as swiglu.
kernel void gateTable(device bfloat *table,ID){
    table[i]=bfloat(silu(float(as_type<bfloat>(ushort(i)))));
}
