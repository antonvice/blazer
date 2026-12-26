// Replay the three ranges of each decode miss in parallel, then as one packed record.
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>

static constexpr size_t stride=3<<20;
struct Miss { size_t off[3],size[3],total; };
static Miss misses[256]{};
static void nocache(int fd) {
    assert(!fcntl(fd,F_NOCACHE,1) && !fcntl(fd,F_RDAHEAD,0));
}
int main(int argc,char **argv) {
    assert(argc==2);
    const int src=open(argv[1],O_RDONLY);
    auto temp=tmpfile();
    assert(src>=0 && temp);
    const int fd=fileno(temp);
    nocache(src); nocache(fd);
    const auto page=size_t(getpagesize());
    auto alloc=[&]{
        void *p=nullptr;
        assert(!posix_memalign(&p,page,3*stride));
        return static_cast<char *>(p);
    };
    auto parts=alloc(),packed=alloc();
    for(int i=0;i<256;i++){
        auto &m=misses[i];
        for(int j=0;j<3;j++){
            assert(scanf("%zu %zu",&m.off[j],&m.size[j])==2);
            assert(m.size[j]+page<=stride && m.total+m.size[j]<=stride);
            assert(pread(src,packed+m.total,m.size[j],m.off[j])==ssize_t(m.size[j]));
            m.total+=m.size[j];
        }
        size_t padded=(m.total+page-1)/page*page;
        memset(packed+m.total,0,padded-m.total);
        m.total=padded;
        assert(pwrite(fd,packed,m.total,i*stride)==ssize_t(m.total));
    }
    assert(!fsync(fd));
    puts("pair,split_ns,packed_ns,bytes");
    auto queue=dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0);
    for(int round=0;round<3;round++) for(int i=0;i<256;i++){
        int id=(i*157+41*round)%256;
        const auto m=misses[id];
        long long ns[2];
        for(int k=0;k<2;k++){
            int kind=(i+round+k)%2;
            auto t=std::chrono::steady_clock::now();
            if(kind==0){
                dispatch_apply(3,queue,^(size_t j){
                    size_t skew=m.off[j]%page, n=(skew+m.size[j]+page-1)/page*page;
                    assert(pread(src,parts+stride*j,n,m.off[j]-skew)>=ssize_t(skew+m.size[j]));
                });
            }else assert(pread(fd,packed,m.total,id*stride)==ssize_t(m.total));
            ns[kind]=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-t).count();
        }
        size_t off=0;
        for(int j=0;j<3;j++){
            assert(!memcmp(parts+j*stride+m.off[j]%page,packed+off,m.size[j]));
            off+=m.size[j];
        }
        printf("%d,%lld,%lld,%zu\n",id,ns[0],ns[1],off);
    }
    fclose(temp);close(src);free(parts);free(packed);
}
