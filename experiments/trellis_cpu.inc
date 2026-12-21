// Batch-one comparison on the same shared Metal buffers. No GPU fence per layer.
#include <arm_neon.h>
extern "C" void trellis_dot4(const int8_t*,const int8_t*,size_t,int*);
static float *ptr(Buffer x){return (float*)x.contents;}
static float bf(float v){
    unsigned b=std::bit_cast<unsigned>(v);
    return std::bit_cast<float>((b+32767+((b>>16)&1))&0xffff0000u);
}
static float silu(float v){return v/(1+expf(-v));}
static float dot(const float *x,const float *y,int n){
    auto a=vdupq_n_f32(0);
    for(int j=0;j<n;j+=4)a=vfmaq_f32(a,vld1q_f32(x+j),vld1q_f32(y+j));
    return vaddvq_f32(a);
}
static void rms(float *y,const float *x,Buffer w,int n){
    float r=1/sqrtf(dot(x,x,n)/n+1e-6f);
    for(int j=0;j<n;j++)y[j]=bf(bf(x[j]*r)*bf(ptr(w)[j]+1));
}
static void cpuLinear(const Matrix &m,const float *x,float *y){
    int k=m.k,d=k/(k&-k);
    auto signs=(int*)m.signs.contents;
    auto mix=ptr(m.mix);
    float a[9216];
    for(int j=0;j<k;j+=d)for(int r=0;r<d;r++){
        float s=0;
        for(int z=0;z<d;z++)s=fmaf(x[j+z]*signs[j+z],mix[r*d+z],s);
        a[j+r]=s;
    }
    for(int b=d;b<k;b*=2)for(int j=0;j<k;j+=2*b)for(int z=j;z<j+b;z++){
        float p=a[z],q=a[z+b];a[z]=p+q;a[z+b]=p-q;
    }
    float peak=0,inv=1/sqrtf(float(k/d));
    for(int j=0;j<k;j++){a[j]=bf(a[j]*inv);peak=std::max(peak,fabsf(a[j]));}
    int8_t q[9216];int sums[4]={};
    float scale=peak>0?peak/127:1;
    for(int j=0;j<k;j++){q[j]=roundf(a[j]/scale);sums[j%4]+=q[j];}
    float offset=0;
    for(int j=0;j<4;j++)offset+=sums[j]*m.offset[j];
    const auto w=(const int8_t*)m.levels.contents,act=(const int8_t*)q;
    auto scales=ptr(m.scales);
    dispatch_apply(m.n/64,DISPATCH_APPLY_AUTO,^(size_t tile){
        for(size_t j=tile*64;j<tile*64+64;j+=4){
            int s[4];trellis_dot4(w+j*k,act,k,s);
            for(int i=0;i<4;i++)y[j+i]=bf((s[i]*m.level+offset)*scales[j+i]*scale);
        }
    });
}
static void recurrent(const Layer& l,float *p,float *out){
    auto h=ptr(l.history),w=ptr(l.a);
    for(int j=0;j<8192;j++){
        float v=p[j];
        h[4*j+3]=v;p[j]=bf(silu(dot(h+4*j,w+4*j,4)));
        for(int z=0;z<3;z++)h[4*j+z]=h[4*j+z+1];
    }
    dispatch_apply(32,DISPATCH_APPLY_AUTO,^(size_t i){
        auto q=p+i/2*128,k=q+2048;
        float iq=1/sqrtf((dot(q,q,128)+1e-6f)*128),ik=1/sqrtf(dot(k,k,128)+1e-6f);
        float decay=expf(-expf(ptr(l.b)[i])*log1pf(expf(p[12320+i]+ptr(l.c)[i])));
        float beta=1/(1+expf(-p[12288+i]));
        auto state=ptr(l.ssm)+i*128*128;
        auto o=out+i*128;
        for(int b=0;b<128;b++){
            auto s=state+128*b;
            float v=beta*(p[4096+i*128+b]-decay*ik*dot(s,k,128))*ik;
            for(int j=0;j<128;j+=4)vst1q_f32(s+j,vfmaq_n_f32(vmulq_n_f32(vld1q_f32(s+j),decay),vld1q_f32(k+j),v));
            o[b]=dot(s,q,128)*iq;
        }
        float r=1/sqrtf(dot(o,o,128)/128+1e-6f);
        for(int b=0;b<128;b++)o[b]=bf(o[b]*r*ptr(l.d)[b]*silu(p[8192+i*128+b]));
    });
}
static void attend(const Layer &l,float *p,float *out,int pos){
    auto cache=ptr(l.history);
    for(int h=0;h<20;h++){
        auto v=p+256*h;
        rms(v,v,h<16?l.a:l.b,256);
        for(int j=0;j<32;j++){
            float a=pos*powf(1e7f,-float(j)/32),cs=cosf(a),sn=sinf(a),x=v[j];
            v[j]=bf(x*cs-v[j+32]*sn);v[j+32]=bf(x*sn+v[j+32]*cs);
        }
    }
    memcpy(cache+pos*2048,p+4096,2048*4);
    for(int h=0;h<16;h++){
        float a[CTX],peak=-INFINITY,den=0;
        auto base=cache+h/4*256;
        for(int j=0;j<=pos;j++){
            a[j]=dot(p+h*256,base+j*2048,256)/16;
            peak=std::max(peak,a[j]);
        }
        auto o=out+h*256;
        std::fill_n(o,256,0.f);
        for(int j=0;j<=pos;j++){
            float weight=expf(a[j]-peak);den+=weight;
            for(int z=0;z<256;z++)o[z]+=weight*base[j*2048+1024+z];
        }
        for(int z=0;z<256;z++)o[z]=bf((o[z]/den)/(1+expf(-p[6144+h*256+z])));
    }
}
