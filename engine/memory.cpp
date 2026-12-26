// Read metadata only. Never fault in all expert tensors to choose an execution plan.
#include "gguf.h"
#include "ggml-backend.h"
#include <unistd.h>
#include <sys/utsname.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <cstdlib>
#include <string>
#include <sys/stat.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <sys/sysctl.h>
#endif

extern "C" void blazer_host(char *name) {
#ifdef __APPLE__
    size_t size = 128;
    if (!sysctlbyname("machdep.cpu.brand_string", name, &size, nullptr, 0)) return;
#endif
    utsname host{};
    snprintf(name, 128, "%s", uname(&host) == 0 ? host.machine : "unknown");
}

// A local tune only applies until the OS, model, worker or measured kernels change.
extern "C" int blazer_tuned_kernel(const char *root, const char *model) {
#ifdef __APPLE__
    const std::string cache = std::string(root) + "/.cache/";
    const auto profile = cache + "native/metal-4b.profile";
    std::unique_ptr<FILE, decltype(&fclose)> f(fopen(profile.c_str(),"r"), fclose);
    struct stat stamp{};
    if (!f || fstat(fileno(f.get()), &stamp)) return 0;
    char chip[128], line[256];
    blazer_host(chip);
    utsname host{};
    if (uname(&host) || !fgets(line,sizeof(line),f.get()) ||
        std::string(line)!=std::string(chip)+"|"+host.release+"\n") return 0;
    if (!fgets(line,sizeof(line),f.get())) return 0;
    const std::string choice(line);
    const bool qkv = choice=="qkv\n";
    if (!qkv && choice!="ffn\n" && choice!="standard\n") return 0;
    auto current = [&](const std::string &file) {
        struct stat s{};
        return !stat(file.c_str(),&s) && s.st_mtime < stamp.st_mtime;
    };
    const auto bin = cache + "native/build/bin/";
    if (!current(model) || !current(cache+"native/blazer") || !current(bin+"llama-server") ||
        !current(bin+"libggml-metal.dylib") || !current(bin+"libllama.dylib")) return 0;
    if (choice=="standard\n") return 1;
    const auto dir = cache + (qkv ? "step/metal/" : "inline/single/");
    if (current(dir+"libggml-metal.1.dylib") && current(dir+(qkv?"qkv2.metallib":"verify.metallib")))
        return qkv ? 2 : 3;
#endif
    return 0;
}

// Ask the same linked ggml registry the worker uses. No model or inference context.
extern "C" int blazer_device(size_t index, char *id, char *name, int64_t *memory) {
    ggml_log_callback logger;
    void *context;
    ggml_log_get(&logger, &context);
    ggml_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    const auto count = ggml_backend_dev_count();
    ggml_log_set(logger, context);
    if (index >= count) return 0;
    auto dev = ggml_backend_dev_get(index);
    auto type = ggml_backend_dev_type(dev);
    if (type != GGML_BACKEND_DEVICE_TYPE_GPU && type != GGML_BACKEND_DEVICE_TYPE_IGPU) return -1;
    const char *key = ggml_backend_dev_name(dev);
    if (!key || !*key) return -1;
    snprintf(id, 32, "%s", key);
    snprintf(name, 192, "%s", ggml_backend_dev_description(dev));
    size_t available = 0, total = 0;
    ggml_backend_dev_memory(dev, &available, &total);
    memory[0] = available >> 20;
    memory[1] = total >> 20;
    return 1;
}

extern "C" int blazer_terminal() {
    if (!isatty(STDOUT_FILENO)) return 0;
    const auto *term = getenv("TERM");
    return getenv("NO_COLOR") || (term && !strcmp(term, "dumb")) ? 1 : 2;
}

static int64_t available() {
#ifdef __APPLE__
    vm_statistics64_data_t vm{};
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    auto host = mach_host_self();
    auto result = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &n);
    mach_port_deallocate(mach_task_self(), host);
    // Drop file-backed pages if needed. Do not count compressed memory as free.
    if (result == KERN_SUCCESS) return (int64_t(vm.free_count) + vm.external_page_count) * vm_page_size;
#elif defined(__linux__)
    std::unique_ptr<FILE, decltype(&fclose)> f(fopen("/proc/meminfo","r"), fclose);
    char line[128];
    long long kib;
    while (f && fgets(line, sizeof(line), f.get()))
        if (sscanf(line, "MemAvailable: %lld kB", &kib) == 1) return kib * 1024;
#endif
    return 0;
}

// Four waves of eight disjoint half-MiB reads, on the volume holding the weights.
extern "C" int64_t blazer_disk_mib(const char *path) {
#ifdef __APPLE__
    constexpr size_t chunk = 512*1024, reads = 32;
    std::unique_ptr<FILE, decltype(&fclose)> f(fopen(path,"rb"), fclose);
    if (!f) return 0;
    int fd = fileno(f.get());
    struct stat st{};
    if (fstat(fd,&st) || st.st_size < off_t(reads*chunk) ||
        fcntl(fd,F_NOCACHE,1) || fcntl(fd,F_RDAHEAD,0)) return 0;
    void *buf = nullptr;
    if (posix_memalign(&buf, getpagesize(), 8*chunk)) return 0;
    auto *data = static_cast<char *>(buf);
    const auto stride = st.st_size / chunk / reads;
    const auto start = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
    bool ok = true;
    for (size_t i=0; i<reads; i+=8) {
        ssize_t lengths[8];
        auto *done = lengths;
        dispatch_apply(8, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^(size_t j) {
            done[j] = pread(fd, data+j*chunk, chunk, ((i+j)*13 % reads)*stride*chunk);
        });
        for (auto n : lengths) ok &= n == ssize_t(chunk);
    }
    auto ns = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - start;
    free(buf);
    if (ok && ns) return 16000000000LL/ns;
#endif
    return 0;
}

extern "C" int blazer_memory(const char *path, const char *draft, int64_t *info, char *name, char *quant) {
    uint64_t sizes[GGML_TYPE_COUNT] = {};
    std::string file(path), arch;
    if (*draft) {
        struct stat st{};
        if (stat(draft, &st) || !S_ISREG(st.st_mode)) return 0;
        info[1] = st.st_size;
    }
    unsigned parts = 1;
    for (unsigned part=1; part<=parts; ++part) {
        struct stat st{};
        if (stat(file.c_str(), &st) || !S_ISREG(st.st_mode)) return 0;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> g(
            gguf_init_from_file(file.c_str(), {true,nullptr}),gguf_free);
        if (!g) return 0;
        auto *gg = g.get();
        const auto k = gguf_find_key(gg,"general.architecture");
        // Auxiliary shards may contain only split metadata and tensors.
        if (k>=0 && gguf_get_kv_type(gg,k)!=GGUF_TYPE_STRING) return 0;
        const auto split = gguf_find_key(gg,"split.count");
        const auto index = gguf_find_key(gg,"split.no");
        if (split>=0 && gguf_get_kv_type(gg,split)!=GGUF_TYPE_UINT16) return 0;
        const unsigned count = split>=0 ? gguf_get_val_u16(gg,split) : 1;
        if (!count || (part>1 && count!=parts)) return 0;
        if (count>1 && (index<0 || gguf_get_kv_type(gg,index)!=GGUF_TYPE_UINT16 ||
                        unsigned(gguf_get_val_u16(gg,index))+1!=part)) return 0;
        if (part==1) {
            if (k<0) return 0;
            arch = gguf_get_val_str(gg,k);
            snprintf(name,64,"%s",arch.c_str());
            const auto field = [&](const char *s, uint32_t fallback=0) {
                const auto id = gguf_find_key(gg,(arch+"."+s).c_str());
                return id>=0 && gguf_get_kv_type(gg,id)==GGUF_TYPE_UINT32 ? gguf_get_val_u32(gg,id) : fallback;
            };
            const uint32_t heads = field("attention.head_count");
            const auto dim = field("embedding_length") / std::max(1u,heads);
            info[0] = available();
            info[3] = field("expert_count");
            info[4] = field("expert_used_count");
            info[5] = field("block_count");
            const auto interval = std::max(1u,field("full_attention_interval"));
            info[6] = (info[5]+interval-1)/interval;
            info[7] = field("attention.head_count_kv",heads);
            info[8] = field("attention.key_length",dim);
            info[9] = field("attention.value_length",dim);
            info[10] = field("ssm.state_size");
            info[11] = field("ssm.time_step_rank");
            parts = count;
            if (arch=="qwen4exp" && field("ple.ngram_size")>1)
                info[13] = int64_t(field("ple.ngram_size")-1)*field("ple.heads_per_ngram");
        }
        if (k>=0 && arch!=gguf_get_val_str(gg,k)) return 0;
        info[1] += st.st_size;
        const auto data = gguf_get_data_offset(gg);
        if (data > uint64_t(st.st_size)) return 0;
        for (int64_t i=0; i<gguf_get_n_tensors(gg); ++i) {
            const auto offset = gguf_get_tensor_offset(gg,i), size = gguf_get_tensor_size(gg,i);
            if (offset > st.st_size - data || size > st.st_size - data - offset) return 0;
            sizes[gguf_get_tensor_type(gg,i)] += size;
            const char *t = gguf_get_tensor_name(gg,i);
            if (strstr(t,".ffn_") && strstr(t,"_exps.weight")) info[2] += gguf_get_tensor_size(gg,i);
            // Match lazy_read::add's automatic 4 GiB threshold.
            if (info[13] && !strcmp(t,"per_layer_token_embd.weight") && gguf_get_tensor_size(gg,i)>(4ULL<<30))
                info[12] = gguf_get_tensor_size(gg,i);
        }
        if (part < parts) {
            char suffix[32];
            snprintf(suffix,sizeof(suffix),"-%05u-of-%05u.gguf",part,parts);
            const auto pos = file.rfind(suffix);
            if (pos==std::string::npos || pos+strlen(suffix)!=file.size()) return 0;
            snprintf(suffix,sizeof(suffix),"-%05u-of-%05u.gguf",part+1,parts);
            file.replace(pos,std::string::npos,suffix);
        }
    }
    auto largest = std::max_element(sizes, sizes+GGML_TYPE_COUNT);
    if (!*largest) return 0;
    snprintf(quant,64,"%s",ggml_type_name(ggml_type(largest-sizes)));
    return info[1]>0 && info[1]>=info[2] && info[5]>0;
}
