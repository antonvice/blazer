#include <cassert>
#include <cstdint>
extern "C" int lab_mtp_decision(int64_t,int64_t,int64_t,int64_t,int,int,int);
int main(){
    // 100 ms single-token reference, including one large outlier.
    auto decide=[](int ms,int passes,int hits,int warned){
        return lab_mtp_decision(100000,100000,800000,ms*1000,passes,hits,warned);
    };
    assert(!decide(3000,7,0,1));
    assert(!decide(1296,8,4,1));
    assert(decide(1297,8,4,0)==1);
    assert(decide(1297,8,4,1)==2);
    assert(!decide(1297,8,7,1));
    assert(decide(1200,8,2,0)==2);
    assert(!lab_mtp_decision(0,500,400,30000,8,0,1));
}
