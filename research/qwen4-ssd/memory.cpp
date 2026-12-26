// Process counters, sampled without spawning a new utility per token.
#include <libproc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <unistd.h>

int main(int argc, char **argv) {
    const bool swap = argc == 3 && !std::strcmp(argv[2], "--swap");
    if (!swap && argc != 2) return 2;
    xsw_usage usage{};
    const int pid = std::atoi(argv[1]);
    rusage_info_v4 r{};
    int pressure = 0, tick = 0;
    while (!proc_pid_rusage(pid, RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t *>(&r))) {
        if (tick++ % 40 == 0) {
            size_t n = sizeof(pressure);
            sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &n, nullptr, 0);
            if (swap) {
                n = sizeof(usage);
                if (sysctlbyname("vm.swapusage", &usage, &n, nullptr, 0)) return 1;
            }
        }
        std::printf("%llu %llu %llu %llu %d", r.ri_resident_size, r.ri_phys_footprint,
                    r.ri_lifetime_max_phys_footprint, r.ri_diskio_bytesread, pressure);
        if (swap) std::printf(" %llu", usage.xsu_used);
        std::putchar('\n');
        std::fflush(stdout);
        usleep(25000);
    }
}
