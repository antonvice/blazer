// Four exact QTIP integer products. K is a positive multiple of 64.
.text
.p2align 5
.globl _trellis_dot4
_trellis_dot4:
    add x4, x0, x2
    add x5, x4, x2
    add x6, x5, x2
    movi v0.4s, #0
    movi v1.4s, #0
    movi v2.4s, #0
    movi v3.4s, #0
1:
    ldp q4, q5, [x1], #32
    ldp q16, q17, [x0], #32
    ldp q18, q19, [x4], #32
    ldp q20, q21, [x5], #32
    ldp q22, q23, [x6], #32
    sdot v0.4s, v16.16b, v4.16b
    sdot v1.4s, v18.16b, v4.16b
    sdot v2.4s, v20.16b, v4.16b
    sdot v3.4s, v22.16b, v4.16b
    sdot v0.4s, v17.16b, v5.16b
    sdot v1.4s, v19.16b, v5.16b
    sdot v2.4s, v21.16b, v5.16b
    sdot v3.4s, v23.16b, v5.16b
    subs x2, x2, #32
    b.ne 1b
    addp v0.4s, v0.4s, v1.4s
    addp v2.4s, v2.4s, v3.4s
    addp v0.4s, v0.4s, v2.4s
    str q0, [x3]
    ret
