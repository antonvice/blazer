"""CPU operators shared across GGUF architectures. No model dimensions are baked in."""
from std.math import fma, sqrt

comptime In = Pointer[Float32, ImmUntrackedOrigin]
comptime Out = Pointer[Float32, MutUntrackedOrigin]
comptime V = SIMD[DType.float32, 4]


def horizontal(v: V) -> Float32:
    return (v[0] + v[1]) + (v[2] + v[3])


def recurrent_row(previous: In, state: Out, key: In, query: In, value: Float32,
                  decay: Float32, beta: Float32, width: Int) -> Float32:
    # Match the four NEON accumulators and reduction order in the CPU reference.
    # Updating one row while it is hot avoids passes over the entire head state.
    var sums = Array[V, 4](fill=V(0))
    for block in range(width // 16):
        comptime for lane in range(4):
            var i = block * 16 + lane * 4
            var decayed = previous.unsafe_load[width=4](i) * decay
            sums[lane] = fma(decayed, key.unsafe_load[width=4](i), sums[lane])
    var prediction = horizontal((sums[0] + sums[2]) + (sums[1] + sums[3]))
    var delta = (value - prediction) * beta
    sums = Array[V, 4](fill=V(0))
    for block in range(width // 16):
        comptime for lane in range(4):
            var i = block * 16 + lane * 4
            var decayed = previous.unsafe_load[width=4](i) * decay
            var updated = fma(key.unsafe_load[width=4](i), V(delta), decayed)
            state.unsafe_store(i, updated)
            sums[lane] = fma(updated, query.unsafe_load[width=4](i), sums[lane])
    return horizontal((sums[0] + sums[2]) + (sums[1] + sums[3]))


@export("lab_delta_head")
def delta_head(previous: In, state: Out, key: In, query: In, values: In,
               output: Out, decay: Float32, beta: Float32, scale: Float32, width: Int) abi("C"):
    for row in range(width):
        var result = recurrent_row(previous.unsafe_offset(row * width), state.unsafe_offset(row * width),
                                   key, query, values.unsafe_load(row), decay, beta, width)
        output.unsafe_store(row, result * scale)


@export("lab_weighted_rms")
def weighted_rms(x: In, weight: In, y: Out, width: Int, eps: Float32, weighted: Int32) abi("C"):
    # Round each product in FP32 like ggml, then widen before accumulating.
    var sums = SIMD[DType.float64, 4](0)
    for i in range(width // 4):
        var v = x.unsafe_load[width=4](4 * i)
        sums += (v * v).cast[DType.float64]()
    var mean = Float32(sums.reduce_add() / Float64(width))
    var factor = 1 / sqrt(mean + eps)
    for i in range(width // 4):
        var v = x.unsafe_load[width=4](4 * i) * factor
        if weighted:
            v *= weight.unsafe_load[width=4](4 * i)
        y.unsafe_store(4 * i, v)


@export("lab_delta_tile_128")
def delta_tile_128(previous: In, state: Out, key: In, query: In, values: In, output: Out,
                   decay: In, beta: In, scale: Float32, tokens: Int, sk: Int, sq: Int,
                   sv: Int, so: Int) abi("C"):
    comptime width = 128
    comptime rows = 4
    # Reuse each key and query vector across adjacent, independent state rows.
    # Bound the working set across prompt tokens without pinning a whole row in registers.
    for base in range(0, width, rows):
        for t in range(tokens):
            var old = previous.unsafe_offset(base * width)
            if t != 0:
                old = state.unsafe_offset(base * width)
            var dst = state.unsafe_offset(base * width)
            var sums = Array[V, rows * 4](fill=V(0))
            var d = decay.unsafe_load(t)
            for block in range(width // 16):
                comptime for lane in range(4):
                    var i = block * 16 + 4 * lane
                    var k = key.unsafe_load[width=4](t * sk + i)
                    comptime for r in range(rows):
                        var x = old.unsafe_load[width=4](r * width + i) * d
                        sums[r * 4 + lane] = fma(x, k, sums[r * 4 + lane])
            var delta = Array[Float32, rows](fill=0)
            comptime for r in range(rows):
                var j = r * 4
                var pred = horizontal((sums[j] + sums[j+2]) + (sums[j+1] + sums[j+3]))
                delta[r] = (values.unsafe_load(t * sv + base + r) - pred) * beta.unsafe_load(t)
            sums = Array[V, rows * 4](fill=V(0))
            for block in range(width // 16):
                comptime for lane in range(4):
                    var i = block * 16 + lane * 4
                    var k = key.unsafe_load[width=4](t * sk + i)
                    var q = query.unsafe_load[width=4](t * sq + i)
                    comptime for r in range(rows):
                        var decayed = old.unsafe_load[width=4](r * width + i) * d
                        var x = fma(k, V(delta[r]), decayed)
                        dst.unsafe_store(r * width + i, x)
                        sums[r * 4 + lane] = fma(x, q, sums[r * 4 + lane])
            comptime for r in range(rows):
                var j = r * 4
                var result = horizontal((sums[j] + sums[j+2]) + (sums[j+1] + sums[j+3]))
                output.unsafe_store(t * so + base + r, result * scale)
