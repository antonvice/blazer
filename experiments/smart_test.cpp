// Exercise the exact exported Mojo policy without running a model.
#include <cassert>
#include <cstdint>
#include <cstring>
extern "C" uint8_t lab_script(const uint8_t *,int32_t);
extern "C" int32_t lab_choose_rows(const int32_t *,int32_t,const uint8_t *,int32_t,
                                   uint8_t *,int64_t *,int32_t);
extern "C" int32_t lab_shutdown(int64_t,int64_t,int32_t,int32_t);

int main() {
    const char *pieces[]={"text"," 字","한","я","ع","अ","ก","π","ê","\xe1","\x80\x80"};
    for(int i=0;i<11;i++) assert(lab_script((const uint8_t *)pieces[i],strlen(pieces[i]))==(i<9?i:0));
    int32_t tokens[]={-1,9,1,2,2,2,3};
    uint8_t scripts[]={0,0,1,0,1,0,1}, in[]={0,1,0,0,0,0,0};
    int64_t rows[]={-1,-1,-1,-1};
    assert(lab_choose_rows(tokens,7,scripts,7,in,rows,3)==3);
    assert(rows[0]==3 && rows[1]==2 && rows[2]==4 && rows[3]==-1);
    assert(lab_choose_rows(tokens,7,scripts,7,in,rows,0)==0);
    assert(lab_choose_rows(tokens,0,scripts,7,in,rows,3)==0);
    assert(!lab_shutdown(0,2000000,8,0));
    assert(!lab_shutdown(90000,2000000,7,0));
    assert(!lab_shutdown(90000,1555200,8,8));
    assert(lab_shutdown(90000,1555201,8,8));
    assert(!lab_shutdown(90000,1555201,8,16));
}
