// Check the live decision hook against a fake clock and the linked Mojo object.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
static int64_t clock_us = 1;
static int64_t ggml_time_us(){return clock_us;}
static constexpr bool lab_cost_pilot = false;
#include "cost.inc"

int main(){
    unsetenv("LAB_COST_TRACE");
    lab_mtp_cost s;
    auto round=[&](int cap, float confidence, int accepted, int verify, bool full=false){
        s.begin(cap,full);
        while(!s.stop(confidence)) assert(s.width<cap);
        assert(s.width>=1 && s.width<=cap);
        clock_us+=10000*s.width;
        s.ready=clock_us;
        clock_us+=verify;
        s.verified(s.width+1);
        s.accept(accepted);
        return s.width;
    };
    for(int i=0;i<3;++i) assert(round(3,0.9f,0,120000)==3);
    assert(s.attempts[1]==0 && s.attempts[2]==0); // unverified suffixes
    assert(round(3,0.01f,0,120000)==1);
    assert(round(3,0.99f,2,120000)==3);
    assert(round(1,1,0,120000)==1);
    assert(round(2,1,0,120000)==2);
    while(s.passes<12) assert(round(3,0.01f,0,120000)==1);
    assert(round(3,0.01f,0,120000)==3); // recover after repeated misses
    assert(round(3,0.1f,0,120000,true)==3);
    assert(s.passes==1 && s.attempts[0]==1 && s.full);
    assert(lab_mtp_margin(0.5f,1.5f,0,0,10000,20000,20000,1)<0);
    assert(lab_mtp_margin(0.5f,1.5f,0,0,10000,120000,120000,1)>0);
    puts("Cost policy bounds, confidence, timing, feedback and reset checks passed");
}
