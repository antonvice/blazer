"""Weighted least squares for fixed IQ codewords. Fit one scale per 256 weights."""
from std.math import fma

comptime In = Pointer[Float32, ImmUntrackedOrigin]
comptime Out = Pointer[Float32, MutUntrackedOrigin]
comptime Vec = SIMD[DType.float32, 4]


@export("blazer_block_stats")
def block_stats(target: In, decoded: In, importance: In, stats: Out, cols: Int, rows: Int) abi("C"):
    for row in range(rows):
        for block in range(cols // 256):
            var energy = Vec(0)
            var dot = Vec(0)
            var norm = Vec(0)
            for i in range(64):
                var col = block * 256 + i * 4
                var w = target.unsafe_load[width=4](row * cols + col)
                var q = decoded.unsafe_load[width=4](row * cols + col)
                var a = importance.unsafe_load[width=4](col)
                energy = fma(a * w, w, energy)
                dot = fma(a * w, q, dot)
                norm = fma(a * q, q, norm)
            var j = (row * (cols // 256) + block) * 3
            stats.unsafe_store(j, energy.reduce_add())
            stats.unsafe_store(j + 1, dot.reduce_add())
            stats.unsafe_store(j + 2, norm.reduce_add())
