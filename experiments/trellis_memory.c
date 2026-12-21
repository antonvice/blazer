// Post-response snapshot of the server process only, in bytes.
#include <libproc.h>
#include <stdio.h>
#include <stdlib.h>
int main(int argc,char **argv){
    struct rusage_info_v4 info;
    if(argc!=2||proc_pid_rusage(atoi(argv[1]),RUSAGE_INFO_V4,(rusage_info_t*)&info))return 1;
    printf("{\"footprint\":%llu,\"rss\":%llu,\"peak\":%llu}\n",
           info.ri_phys_footprint,info.ri_resident_size,info.ri_lifetime_max_phys_footprint);
}
