// Measure the named server process, including the kernel-recorded physical high-water mark.
#include <libproc.h>
#include <sys/resource.h>
#include <cstdio>
#include <cstdlib>
int main(int argc, char **argv) {
    if (argc != 2) return 2;
    rusage_info_v4 r{};
    if (proc_pid_rusage(std::atoi(argv[1]), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&r))) {
        std::perror("proc_pid_rusage"); return 1;
    }
    std::printf("%llu %llu %llu\n", r.ri_phys_footprint, r.ri_lifetime_max_phys_footprint, r.ri_resident_size);
}
