/* x0: source, x1: dest, x2: width (>0, multiple of 16); s0: eps */
.text
.p2align 4
.globl _rms_asm
_rms_asm:
    mov x3, x0
    mov x4, x2
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
    movi v4.4s, #0
1:
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
    fmla v1.4s, v16.4s, v16.4s
    fmla v2.4s, v17.4s, v17.4s
    fmla v3.4s, v18.4s, v18.4s
    fmla v4.4s, v19.4s, v19.4s
    add x3, x3, #64
    subs x4, x4, #16
    b.ne 1b
    fadd v1.4s, v1.4s, v2.4s
    fadd v3.4s, v3.4s, v4.4s
    fadd v1.4s, v1.4s, v3.4s
    faddp v1.4s, v1.4s, v1.4s
    faddp v1.4s, v1.4s, v1.4s
    ucvtf s2, x2
    fdiv s1, s1, s2
    fadd s1, s1, s0
    fsqrt s1, s1
    fmov s2, #1.0
    fdiv s1, s2, s1
2:
    ldp q16, q17, [x0]
    ldp q18, q19, [x0, #32]
    fmul v16.4s, v16.4s, v1.s[0]
    fmul v17.4s, v17.4s, v1.s[0]
    fmul v18.4s, v18.4s, v1.s[0]
    fmul v19.4s, v19.4s, v1.s[0]
    stp q16, q17, [x1]
    stp q18, q19, [x1, #32]
    add x0, x0, #64
    add x1, x1, #64
    subs x2, x2, #16
    b.ne 2b
    ret
