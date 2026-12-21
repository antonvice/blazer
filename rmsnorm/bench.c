#include "ggml-cpu-impl.h"
#include <arm_neon.h>
#include <dlfcn.h>
#include <stdio.h>
#include <time.h>
typedef void (*ggml_rms_fn)(const struct ggml_compute_params *, struct ggml_tensor *);
extern void rms_asm(const float*, float*, size_t, float);
#ifdef WITH_MOJO
extern void rms_mojo(const float*, float*, size_t, float);
extern void rms_mojo_neon(const float*, float*, size_t, float);
#endif
static const char *const methods[] = {
    "ggml_cpu", "neon", "assembly",
#ifdef WITH_MOJO
    "mojo", "mojo_neon_reduce",
#endif
};
enum { NUM_METHODS = sizeof(methods) / sizeof(methods[0]) };
static volatile float sink;
static const float eps = 1e-6f;
static uint32_t rng=123456789;
static uint32_t next(void){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static double now(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
__attribute__((noinline)) static void rms_neon(const float *x,float *y,size_t n,float e){
    float32x4_t a=vdupq_n_f32(0),b=a,c=a,d=a;
    for(size_t j=0;j<n;j+=16){
        float32x4x4_t w=vld1q_f32_x4(x+j);
        a=vfmaq_f32(a,w.val[0],w.val[0]);b=vfmaq_f32(b,w.val[1],w.val[1]);
        c=vfmaq_f32(c,w.val[2],w.val[2]);d=vfmaq_f32(d,w.val[3],w.val[3]);
    }
    float k=1.0f/sqrtf(vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)))/(float)n+e);
    for(size_t j=0;j<n;j+=16){
        float32x4x4_t w=vld1q_f32_x4(x+j);
        for(int i=0;i<4;i++)w.val[i]=vmulq_n_f32(w.val[i],k);
        vst1q_f32_x4(y+j,w);
    }
}
static void run(int m,ggml_rms_fn g,const struct ggml_compute_params *p,struct ggml_tensor *o,struct ggml_tensor *i,size_t n) {
    if(m==0)g(p,o);
    else if(m==1)rms_neon(i->data,o->data,n,eps);
#ifdef WITH_MOJO
    else if(m==3)rms_mojo(i->data,o->data,n,eps);
    else if(m==4)rms_mojo_neon(i->data,o->data,n,eps);
#endif
    else rms_asm(i->data,o->data,n,eps);
}
static int bench(size_t n,ggml_rms_fn g){
    struct ggml_context *c=ggml_init((struct ggml_init_params){.mem_size=1024*1024});
    if(!c)return 1;
    struct ggml_tensor *i=ggml_new_tensor_1d(c,GGML_TYPE_F32,n), *o=ggml_rms_norm(c,i,eps);
    struct ggml_compute_params p={.ith=0,.nth=1};
    float *x=i->data,*y=o->data;
    double err[NUM_METHODS]={0},t[NUM_METHODS][9];
    for(int test=0;test<5;test++){
        double ss=0;
        for(size_t j=0;j<n;j++){
            float r=((int)(next()%20001)-10000)*0.0001f;
            x[j]=test==0?0:test==1?r*1e-5f:test==2?(j==n-1?100.0f:0):test==3?r*1e4f:r;
            ss+=(double)x[j]*x[j];
        }
        double k=1/sqrt(ss/n+eps);
        for(int m=0;m<NUM_METHODS;m++){
            for(size_t j=0;j<n;j++) y[j]=NAN;
            run(m,g,&p,o,i,n);
            for(size_t j=0;j<n;j++){
                double ref=x[j]*k,d=fabs(y[j]-ref);
                if(!isfinite(y[j])||d>3e-6*(1+fabs(ref))){
                    fprintf(stderr,"FAIL n=%zu case=%d method=%d idx=%zu err=%g\n",n,test,m,j,d);return 1;
                }
                if(d>err[m])err[m]=d;
            }
        }
    }
    const unsigned reps=50000;
    for(int m=0;m<NUM_METHODS;m++) for(int j=0;j<1000;j++)run(m,g,&p,o,i,n);
    for(int k=0;k<9;k++)for(int j=0;j<NUM_METHODS;j++){
        int m=(k+j)%NUM_METHODS;
        double a=now();
        for(unsigned q=0;q<reps;q++){
            run(m,g,&p,o,i,n);
            __asm__ volatile("" : : "r"(y) : "memory");
        }
        t[m][k]=(now()-a)*1e9/reps;
        sink=y[0];
    }
    for(int m=0;m<NUM_METHODS;m++){
        qsort(t[m],9,sizeof(double),cmp);
        printf("%zu,%s,%.2f,%.2f,%.2f,%.9g\n",n,methods[m],t[m][4],t[m][0],t[m][8],err[m]);
    }
    ggml_free(c);
    return 0;
}
int main(int argc,char **argv){
    if(argc!=2)return 2;
    void *h=dlopen(argv[1],RTLD_NOW|RTLD_LOCAL);
    if(!h){fprintf(stderr,"%s\n",dlerror());return 1;}
    void *sym=dlsym(h,"ggml_compute_forward_rms_norm");
    if(!sym){fprintf(stderr,"%s\n",dlerror());return 1;}
    ggml_rms_fn f; _Static_assert(sizeof(f)==sizeof(sym),"function pointer ABI"); memcpy(&f,&sym,sizeof(f));
    puts("width,variant,median_ns,min_ns,max_ns,max_abs_error_vs_fp64");
    return bench(128,f)||bench(256,f)||bench(1024,f)||bench(3584,f);
}
