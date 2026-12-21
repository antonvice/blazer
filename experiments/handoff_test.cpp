#include <cassert>
#include <cstdint>
extern "C" int64_t lab_handoff_offset(const int32_t *, int32_t, int32_t, int64_t);
int main() {
    const int32_t a[]={0,1,2,3}, b[]={128,129,130}, gap[]={0,2}, rev[]={2,1}, dup[]={0,0}, bad[]={-1};
    assert(lab_handoff_offset(a,1,1,10240)==0);
    assert(lab_handoff_offset(a,4,4,10240)==0);
    assert(lab_handoff_offset(b,3,131,10240)==128*10240);
    assert(lab_handoff_offset(b,3,130,10240)==-1);
    assert(lab_handoff_offset(gap,2,3,10240)==-1);
    assert(lab_handoff_offset(rev,2,3,10240)==-1);
    assert(lab_handoff_offset(dup,2,3,10240)==-1);
    assert(lab_handoff_offset(bad,1,1,10240)==-1);
    assert(lab_handoff_offset(a,0,4,10240)==-1);
    assert(lab_handoff_offset(a,1,4,0)==-1);
}
