#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#include <dlfcn.h>
#include <string.h>
typedef void (*ggml_dot_fn)(int, float *, size_t, const void *, size_t, const void *, size_t, int);
static ggml_dot_fn ggml_dot;
#endif

typedef struct { _Float16 d; uint8_t q[16]; } Q4;
typedef struct { _Float16 d; int8_t q[32]; } Q8;
_Static_assert(sizeof(Q4)==18 && sizeof(Q8)==34,"GGML block layout");
static uint32_t rng = 123456789;
static uint32_t next(void) {rng ^= rng<<13; rng ^= rng>>17; rng ^= rng<<5; return rng;}
static volatile float sink;
static float scalar(size_t n, const Q4 *w, const Q8 *x) {
    float acc=0;
    for(size_t i=0;i<n;i++) {
        int d=0;
        for(int j=0;j<16;j++) d+=((w[i].q[j]&15)-8)*x[i].q[j]+((w[i].q[j]>>4)-8)*x[i].q[j+16];
        acc += d*((float)w[i].d*(float)x[i].d);
    }
    return acc;
}
#if defined(__aarch64__)
extern void q4_dot2(size_t, const Q4 *, const Q4 *, const Q8 *, float *);
enum {
    NEON_ROW1, NEON_ROW2, ASM_ROW2,
#ifdef WITH_MOJO
    MOJO_ROW2,
#endif
    GGML_ROW1, NUM_MODES
};
static const char *const mode_names[NUM_MODES] = {
    "neon_row1", "neon_row2", "asm_row2",
#ifdef WITH_MOJO
    "mojo_row2",
#endif
    "ggml_lib_row1"
};
#ifdef WITH_MOJO
extern void q4_dot2_mojo(size_t, const Q4 *, const Q4 *, const Q8 *, float *);
#endif
static inline float32x4_t block(float32x4_t acc,const Q4 *w,int8x16_t lo,int8x16_t hi,float dx) {
    uint8x16_t p=vld1q_u8(w->q);
    int8x16_t l=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(p,vdupq_n_u8(15))),vdupq_n_s8(8));
    int8x16_t h=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(p,4)),vdupq_n_s8(8));
    int32x4_t d=vdotq_s32(vdotq_s32(vdupq_n_s32(0),l,lo),h,hi);
    return vfmaq_n_f32(acc,vcvtq_f32_s32(d),(float)w->d*dx);
}
__attribute__((noinline)) static float dot1(size_t n,const Q4 *a,const Q8 *x) {
    float32x4_t p=vdupq_n_f32(0);
    for(size_t i=0;i<n;i++) p=block(p,a+i,vld1q_s8(x[i].q),vld1q_s8(x[i].q+16),(float)x[i].d);
    return vaddvq_f32(p);
}
__attribute__((noinline)) static void dot2c(size_t n,const Q4 *a,const Q4 *b,const Q8 *x,float *out) {
    float32x4_t p=vdupq_n_f32(0),q=p;
    for(size_t i=0;i<n;i++) {
        int8x16_t lo=vld1q_s8(x[i].q),hi=vld1q_s8(x[i].q+16);
        float dx=x[i].d;
        p=block(p,a+i,lo,hi,dx); q=block(q,b+i,lo,hi,dx);
    }
    out[0]=vaddvq_f32(p); out[1]=vaddvq_f32(q);
}
#else
#define dot1 scalar
enum { NUM_MODES = 1 };
static const char *const mode_names[NUM_MODES] = {"portable_scalar_only"};
#endif
static void mat(int mode,size_t rows,size_t n,const Q4 *w,const Q8 *x,float *y) {
    size_t i=0;
#if defined(__aarch64__)
    if(mode==GGML_ROW1){for(;i<rows;i++) ggml_dot((int)(n*32),y+i,0,w+i*n,0,x,0,1);return;}
    if (mode != NEON_ROW1) {
        void (*pair)(size_t, const Q4 *, const Q4 *, const Q8 *, float *) =
            mode == NEON_ROW2 ? dot2c : q4_dot2;
#ifdef WITH_MOJO
        if (mode == MOJO_ROW2) pair = q4_dot2_mojo;
#endif
        for (; i+1 < rows; i+=2) pair(n,w+i*n,w+(i+1)*n,x,y+i);
    }
#else
    (void)mode;
#endif
    for(;i<rows;i++) y[i]=dot1(n,w+i*n,x);
}
static double now(void) {struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int cmp(const void*a,const void*b){double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y);}
static int bench(size_t width,size_t rows,int loops) {
    size_t n=width/32; Q4 *w=malloc(rows*n*sizeof(*w));Q8 *x=malloc(n*sizeof(*x));float *y=malloc(rows*sizeof(*y));
    if(!w||!x||!y) return 1;
    for(size_t i=0;i<rows*n;i++){w[i].d=(_Float16)(((int)(next()%255)-127)/4096.f);for(int j=0;j<16;j++)w[i].q[j]=(uint8_t)next();}
    for(size_t i=0;i<n;i++){x[i].d=(_Float16)((next()%127+1)/4096.f);for(int j=0;j<32;j++)x[i].q[j]=(int8_t)((int)(next()%255)-127);}
    double times[NUM_MODES][9]; float err[NUM_MODES]={0};
#if defined(__aarch64__)
    const int modes=ggml_dot?NUM_MODES:GGML_ROW1;
#else
    const int modes=1;
#endif
    for(int m=0;m<modes;m++){
        for(size_t i=0;i<rows;i++) y[i]=NAN;
        mat(m,rows,n,w,x,y);
        for(size_t i=0;i<rows;i++){float ref=scalar(n,w+i*n,x),e=fabsf(ref-y[i]);if(!isfinite(y[i])||e>0.00015f*(1+fabsf(ref))){fprintf(stderr,"FAIL mode=%d row=%zu got=%g want=%g\n",m,i,y[i],ref);return 1;}err[m]=fmaxf(err[m],e);}
    }
    for(int k=0;k<9;k++)for(int j=0;j<modes;j++){int m=(k+j)%modes;double t=now();for(int z=0;z<loops;z++){mat(m,rows,n,w,x,y);sink+=y[(unsigned)z%rows];}times[m][k]=(now()-t)*1e6/loops;}
    for(int m=0;m<modes;m++){qsort(times[m],9,sizeof(double),cmp);printf("%zux%zu,%s,%.2f,%.2f,%.2f,%.9g\n",rows,width,
    mode_names[m],
    times[m][4],times[m][0],times[m][8],err[m]);}
    free(w);free(x);free(y);return 0;
}
int main(void){
#if defined(__aarch64__)
    const char *lib=getenv("GGML_CPU_LIB");
    if(lib && lib[0]){
        void *h=dlopen(lib,RTLD_NOW|RTLD_LOCAL);
        if(!h){fprintf(stderr,"dlopen: %s\n",dlerror());return 1;}
        void *sym=dlsym(h,"ggml_vec_dot_q4_0_q8_0");
        if(!sym){fprintf(stderr,"dlsym: %s\n",dlerror());return 1;}
        _Static_assert(sizeof(ggml_dot)==sizeof(sym),"function pointer ABI");
        memcpy(&ggml_dot,&sym,sizeof(sym));
    }
#endif
    puts("rows_x_columns,variant,median_us,min_us,max_us,max_abs_error_vs_scalar");
    return bench(32,3,5000)||bench(1024,3584,80)||bench(3584,1024,80)||bench(1024,248320,2);
}
