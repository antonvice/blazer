// Apple Silicon CPU_REPACK allocations. Reserve a private page-aligned arena,
// then replace completed weight ranges with clean, reclaimable file mappings.
#include <CommonCrypto/CommonDigest.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <mach-o/loader.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <array>
#include <cerrno>
#include <limits>
#include <typeinfo>

namespace {
using digest = std::array<unsigned char, CC_SHA256_DIGEST_LENGTH>;

static void hash_bytes(CC_SHA256_CTX & ctx, const void * src, size_t bytes) {
    auto p = static_cast<const unsigned char *>(src);
    while (bytes) {
        const auto n = static_cast<CC_LONG>(std::min<size_t>(bytes, std::numeric_limits<CC_LONG>::max()));
        CC_SHA256_Update(&ctx, p, n);
        p += n;
        bytes -= n;
    }
}

static digest checksum(const void * data, size_t size) {
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    hash_bytes(ctx, data, size);
    digest out;
    CC_SHA256_Final(out.data(), &ctx);
    return out;
}

static const char * cache_dir() {
    static const char * dir = []() -> const char * {
        const char * path = getenv("LAB_REPACK_CACHE");
        struct stat st{};
        if (!path || path[0] != '/' || lstat(path, &st) || !S_ISDIR(st.st_mode) ||
            st.st_uid != getuid() || (st.st_mode & 0022)) return nullptr;
        return path;
    }();
    return dir;
}

static void free_mapped_arena(ggml_backend_buffer_t b) { munmap(b->context, b->size); }

static ggml_backend_buffer_t mapped_arena(size_t size) {
    void * p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_ANON | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    auto * b = ggml_backend_cpu_buffer_from_ptr(p, size);
    b->iface.free_buffer = free_mapped_arena;
    return b;
}

static std::string cache_path(const ggml_tensor * t, const char * layout, const void * src, size_t bytes) {
    static const auto uuid = [] {
        std::array<unsigned char, 16> id{};
        Dl_info image{};
        if (dladdr(reinterpret_cast<const void *>(&cache_dir), &image)) {
            const auto * h = static_cast<const mach_header_64 *>(image.dli_fbase);
            auto p = reinterpret_cast<const char *>(h + 1);
            for (uint32_t i = 0; i < h->ncmds; ++i) {
                const auto * cmd = reinterpret_cast<const load_command *>(p);
                if (cmd->cmd == LC_UUID) {
                    memcpy(id.data(), reinterpret_cast<const uuid_command *>(p)->uuid, id.size());
                    break;
                }
                p += cmd->cmdsize;
            }
        }
        return id;
    }();
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    hash_bytes(ctx, uuid.data(), uuid.size());
    hash_bytes(ctx, layout, strlen(layout) + 1);
    hash_bytes(ctx, &t->type, sizeof(t->type));
    hash_bytes(ctx, t->ne, sizeof(t->ne));
    hash_bytes(ctx, src, bytes);
    digest key;
    CC_SHA256_Final(key.data(), &ctx);
    static const char digits[] = "0123456789abcdef";
    std::string path = std::string(cache_dir()) + "/";
    for (auto b : key) { path += digits[b >> 4]; path += digits[b & 15]; }
    return path;
}

static bool write_all(int fd, const void * src, size_t bytes) {
    auto p = static_cast<const char *>(src);
    while (bytes) {
        const auto n = write(fd, p, std::min<size_t>(bytes, 1u << 26));
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) return false;
        bytes -= n;
        p += n;
    }
    return true;
}

static bool install_mapping(int fd, ggml_tensor * t, size_t size) {
    return mmap(t->data, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_FIXED, fd, 0) != MAP_FAILED;
}

static bool load_packed(const std::string & path, ggml_tensor * t, size_t size) {
    int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return false;
    struct stat st{};
    digest want{};
    bool ok = fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_uid == getuid() &&
              static_cast<uint64_t>(st.st_size) == size + want.size() &&
              pread(fd, want.data(), want.size(), size) == ssize_t(want.size());
    if (ok) {
        void * source = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
        ok = source != MAP_FAILED;
        if (ok) {
            ok = checksum(source, size) == want;
            munmap(source, size);
        }
    }
    if (ok) ok = install_mapping(fd, t, size);
    close(fd);
    return ok;
}

static bool save_packed(const std::string & path, ggml_tensor * t, size_t size) {
    auto tmp = path + ".XXXXXX";
    int fd = mkstemp(tmp.data());
    if (fd < 0) return false;
    const auto sum = checksum(t->data, size);
    bool ok = write_all(fd, t->data, size) && write_all(fd, sum.data(), sum.size()) &&
              fsync(fd) == 0 && rename(tmp.c_str(), path.c_str()) == 0;
    if (ok) ok = install_mapping(fd, t, size);
    close(fd);
    unlink(tmp.c_str());
    return ok;
}
} // namespace
