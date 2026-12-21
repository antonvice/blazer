/* Apple/Linux AArch64 ABI: (size_t blocks, const void *row0,
 * const void *row1, const void *q8, float *out). Uses caller-saved regs only. */
.text
.p2align 4
#ifdef __APPLE__
.globl _q4_dot2
_q4_dot2:
#else
.globl q4_dot2
.type q4_dot2,%function
q4_dot2:
#endif
    movi v0.4s, #0
    movi v1.4s, #0
    movi v18.16b, #15
    movi v19.16b, #8
    cbz x0, 2f
1:
    ldur q4, [x3, #2]
    ldur q5, [x3, #18]
    ldr h6, [x3]
    ldr h7, [x1]
    ldr h17, [x2]
    fcvt s6, h6
    fcvt s7, h7
    fcvt s17, h17
    fmul s7, s7, s6
    fmul s17, s17, s6
    ldur q2, [x1, #2]
    ldur q3, [x2, #2]
    ushr v20.16b, v2.16b, #4
    and v2.16b, v2.16b, v18.16b
    ushr v21.16b, v3.16b, #4
    and v3.16b, v3.16b, v18.16b
    sub v20.16b, v20.16b, v19.16b
    sub v2.16b, v2.16b, v19.16b
    sub v21.16b, v21.16b, v19.16b
    sub v3.16b, v3.16b, v19.16b
    movi v22.4s, #0
    movi v23.4s, #0
    sdot v22.4s, v2.16b, v4.16b
    sdot v23.4s, v3.16b, v4.16b
    sdot v22.4s, v20.16b, v5.16b
    sdot v23.4s, v21.16b, v5.16b
    scvtf v22.4s, v22.4s
    scvtf v23.4s, v23.4s
    fmla v0.4s, v22.4s, v7.s[0]
    fmla v1.4s, v23.4s, v17.s[0]
    add x1, x1, #18
    add x2, x2, #18
    add x3, x3, #34
    subs x0, x0, #1
    b.ne 1b
2:
    faddp v0.4s, v0.4s, v1.4s
    faddp v0.4s, v0.4s, v0.4s
    str d0, [x4]
    ret
