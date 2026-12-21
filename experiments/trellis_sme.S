// M4, streaming vector length 512. Packed A[rows/16][K/4][16][4],
// B[K/4][16][4]. One ZA tile is 16 projections x 16 prompt tokens.
.text
.p2align 5
.globl _sme_bytes
_sme_bytes:
    rdsvl x0, #1
    ret
.globl _sme_prompt
_sme_prompt:
    // Switching streaming mode clears Z registers, including the Darwin callee-saved lanes.
    stp d8, d9, [sp, #-64]!
    stp d10, d11, [sp, #16]
    stp d12, d13, [sp, #32]
    stp d14, d15, [sp, #48]
    smstart
    ptrue p0.b
1:
    mov x5, x1
    mov x6, x3
    zero {za}
2:
    ld1b {z0.b}, p0/z, [x0]
    ld1b {z1.b}, p0/z, [x5]
    ld1b {z2.b}, p0/z, [x0, #1, mul vl]
    ld1b {z3.b}, p0/z, [x5, #1, mul vl]
    smopa za0.s, p0/m, p0/m, z0.b, z1.b
    smopa za0.s, p0/m, p0/m, z2.b, z3.b
    add x0, x0, #128
    add x5, x5, #128
    subs x6, x6, #8
    b.ne 2b
    mov w12, #0
3:
    st1w {za0h.s[w12, 0]}, p0, [x2]
    add w12, w12, #1
    add x2, x2, #64
    cmp w12, #16
    b.ne 3b
    subs x4, x4, #16
    b.ne 1b
    smstop
    ldp d14, d15, [sp, #48]
    ldp d12, d13, [sp, #32]
    ldp d10, d11, [sp, #16]
    ldp d8, d9, [sp], #64
    ret
