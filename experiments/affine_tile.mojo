"""Group-64 MLX affine prefill. One SIMD group owns a tile of X @ W.T."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.memory import stack_allocation
from affine import Words, BF, In, Out
from verify4_mma import step, Pair

comptime BFOut = Pointer[BFloat16, MutUntrackedOrigin]


@always_inline
def project[
    bits: Int, rows: Int, tokens: Int, shared: Bool = False,
    rounded: Bool = True, io: DType = DType.float32,
](
    w: Words, scales: BF, biases: BF, x: Pointer[Scalar[io], ImmUntrackedOrigin],
    y: Pointer[Scalar[io], MutUntrackedOrigin], cols: Int32, channels: Int32, length: Int32,
):
    comptime assert bits == 2 or bits == 4
    comptime assert not shared or tokens % 2 == 0
    # Mojo vectors require power-of-two widths, even for the 24-token tile.
    comptime slots = 4 if tokens == 3 else tokens
    comptime shift = 4 if bits == 2 else 3
    comptime mask = UInt32((1 << bits) - 1)
    var k = Int(cols)
    var n = Int(channels)
    var m = Int(length)
    var lane = global_idx.x & 31
    # The 32 lanes hold adjacent pairs of an 8x8 Apple matrix fragment.
    var fm = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var fc = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var row = (global_idx.x >> 5) * (8 * rows) + fm
    var token = global_idx.y * (8 * tokens) + fc
    comptime plane = 8 * tokens * 64
    var tile = stack_allocation[2 * plane if shared else 1, Scalar[io], address_space=AddressSpace.SHARED]()
    var acc = SIMD[DType.float32, 2 * rows * slots](0)
    for g in range(k >> 6):
        var offset = (g & 1) * plane
        comptime if shared:
            # Four SIMD groups reuse the same activation tile. Two planes
            # let us read group g while staging g+1 without a second barrier.
            var tid = global_idx.x & 127
            var segment = (tid & 7) * 8
            comptime for h in range(tokens // 2):
                var local = (tid >> 3) + h * 16
                var src = min(global_idx.y * 8*tokens + local, m-1) * k + 64*g + segment
                tile.unsafe_store(offset + segment * 8*tokens + local*8, x.unsafe_load[width=8](src))
            barrier()
        var scale = SIMD[DType.float32, rows](0)
        var bias = SIMD[DType.float32, rows](0)
        comptime for r in range(rows):
            var i = (row + 8*r) * (k >> 6) + g
            scale[r] = Float32(scales.unsafe_load(i))
            bias[r] = Float32(biases.unsafe_load(i))
        var packed = SIMD[DType.uint32, rows](0)
        comptime for h in range(8):
            var a = SIMD[DType.float32, 2 * slots](0)
            comptime for j in range(2 * tokens):
                # All lanes must reach every MMA, including the final partial token tile.
                comptime if shared:
                    var ix = offset + h*64*tokens + (fc + 8*(j//2) + j%2)*8 + fm
                    a[j] = Float32(tile.unsafe_load(ix))
                else:
                    var ix = min(token + 8*(j//2) + j%2, m-1) * k + 64*g + 8*h + fm
                    a[j] = Float32(x.unsafe_load(ix))
            comptime for r in range(rows):
                comptime if bits == 4 or h % 2 == 0:
                    packed[r] = w.unsafe_load(((row + 8*r)*k + 64*g + 8*h) >> shift)
                var q = packed[r] >> UInt32(bits * (fc + ((8*h) % (32//bits))))
                var u = Float32(q & mask) * scale[r] + bias[r]
                var v = Float32((q >> UInt32(bits)) & mask) * scale[r] + bias[r]
                comptime if rounded:
                    u = Float32(BFloat16(u))
                    v = Float32(BFloat16(v))
                comptime for t in range(tokens):
                    comptime i = 2 * (r * tokens + t)
                    var p = step(u, v, a[2*t], a[2*t+1], Pair(acc[i], acc[i+1]))
                    acc[i] = p[0]
                    acc[i+1] = p[1]
    comptime for t in range(tokens):
        comptime for j in range(2):
            var pos = token + 8*t + j
            if pos < m:
                comptime for r in range(rows):
                    y.unsafe_store(pos*n + row + 8*r, Scalar[io](BFloat16(acc[2*(r*tokens+t)+j])))


def short2(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[2, 2, 2](w, s, b, x, y, k, n, m)


def short4(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[4, 2, 2](w, s, b, x, y, k, n, m)


def shared2(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[2, 2, 4, True](w, s, b, x, y, k, n, m)


def shared4(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    project[4, 2, 4, True](w, s, b, x, y, k, n, m)


def mid2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[2, 2, 3, False, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def mid4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[4, 2, 3, False, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def mini2(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[2, 2, 2, False, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def mini4(w: Words, s: BF, b: BF, x: BF, y: BFOut, k: Int32, n: Int32, m: Int32):
    project[4, 2, 2, False, True, DType.bfloat16](w, s, b, x, y, k, n, m)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[short2]()
    _ = ctx.compile_function[short4]()
    _ = ctx.compile_function[shared2]()
    _ = ctx.compile_function[shared4]()
    _ = ctx.compile_function[mid2]()
    _ = ctx.compile_function[mid4]()
    _ = ctx.compile_function[mini2]()
    _ = ctx.compile_function[mini4]()
