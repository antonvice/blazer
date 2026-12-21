"""Q4_K × F32 prefill on M4. Decode packed nibbles directly into MMA fragments."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.memory import AddressSpace
from max.gpu.sync import barrier
from std.ffi import external_call
from std.memory import stack_allocation

comptime Bytes = Pointer[UInt8, ImmUntrackedOrigin]
comptime Input = Pointer[Float32, ImmUntrackedOrigin]
comptime Output = Pointer[Float32, MutUntrackedOrigin]
comptime HalfMatrix = SIMD[DType.float16, 64]
comptime FloatMatrix = SIMD[DType.float32, 64]


@always_inline
def mma(w: SIMD[DType.float16, 2], x0: Float16, x1: Float16,
        c0: Float32, c1: Float32) -> SIMD[DType.float32, 2]:
    # AIR represents an 8x8 simdgroup matrix as a 64-vector. Only elements
    # 0 and 1 live in this lane, as in Metal's thread_elements() ABI.
    var a = HalfMatrix(0)
    var b = HalfMatrix(0)
    var c = FloatMatrix(0)
    a[0] = w[0]
    a[1] = w[1]
    b[0] = x0
    b[1] = x1
    c[0] = c0
    c[1] = c1
    var d = external_call[
        "air.simdgroup_matrix_8x8_multiply_accumulate.v64f32.v64f16.v64f16.v64f32",
        FloatMatrix,
    ](a, b, c)
    # Direct lane writes avoid constructing two stack pointers per MMA in AIR.
    var pair = SIMD[DType.float32, 2](0)
    pair[0] = d[0]
    pair[1] = d[1]
    return pair


@always_inline
def matmul[tiles: Int, rows: Int, buffers: Int = 0, pad: Int = 0, blocked: Bool = False](
    weights: Bytes, x: Input, y: Output, length: Int32,
):
    # Each SIMD group owns 8 * rows output channels by 8 * tiles tokens.
    # M4 lane layout matches mul_mv_mma_lane_fm/fn in the pinned backend.
    var lane = global_idx.x & 31
    var fm = ((lane >> 2) & 4) + ((lane >> 1) & 3)
    var fc = ((lane >> 1) & 4) + ((lane & 1) << 1)
    var group = global_idx.x >> 5
    comptime groups = 1152 // rows
    var first = (group % groups) * (8 * rows) + fm
    var base = (group // groups) * (tiles * 8)
    var col = base + fc
    var n = Int(length)
    # The four SIMD groups share a tile of 32 tokens by 64 activations.
    # A group boundary never crosses a token tile (groups % 4 == 0).
    comptime assert buffers == 0 or (tiles == 4 and groups % 4 == 0)
    comptime assert not blocked or (buffers > 0 and pad == 0)
    comptime pitch = 64 + pad
    comptime plane = 32 * pitch
    var tile = stack_allocation[
        plane * buffers if buffers else 1, Float16, address_space=AddressSpace.SHARED
    ]()
    var acc = SIMD[DType.float32, rows * tiles * 2](0)
    for block in range(10):
        for pair in range(4):
            var offset = (pair & 1) * plane if buffers == 2 else 0
            comptime if buffers:
                var tid = global_idx.x & 127
                var segment = (tid & 7) * 8
                comptime for half in range(2):
                    var local = (tid >> 3) + 16 * half
                    var src = min(base + local, n - 1) * 2560 + block * 256 + pair * 64 + segment
                    var data = x.unsafe_load[width=8](src).cast[DType.float16]()
                    # The blocked layout keeps each 8x8 operand contiguous.
                    # A 64-channel tile has eight slices of 32 token rows.
                    var dst = segment * 32 + local * 8 if blocked else local * pitch + segment
                    tile.unsafe_store(offset + dst, data)
                # With two planes the previous barrier also protects reuse
                # of the plane last read two iterations ago.
                barrier()
            # Multiple channel tiles reuse the same activation fragments.
            # Keep both scales per row live for all eight MMA steps.
            var a = SIMD[DType.float32, rows * 2](0)
            var b = SIMD[DType.float32, rows * 2](0)
            comptime for r in range(rows):
                var w = weights.unsafe_offset(((first + 8 * r) * 10 + block) * 144)
                var dm = w.unsafe_bitcast[Float16]().unsafe_load[width=2]().cast[DType.float32]()
                var k = (pair & 1) * 2
                var s = w.unsafe_load[width=2](4 + k)
                var m = w.unsafe_load[width=2](8 + k)
                var h = w.unsafe_load[width=2](12 + k)
                var scales = (s & 63) if pair < 2 else ((h & 15) | ((s >> 6) << 4))
                var mins = (m & 63) if pair < 2 else ((h >> 4) | ((m >> 6) << 4))
                comptime for j in range(2):
                    a[r * 2 + j] = Float32(scales[j]) * dm[0]
                    b[r * 2 + j] = Float32(mins[j]) * dm[1]
            comptime for step in range(8):
                var pos = block * 256 + pair * 64 + step * 8 + fm
                var inputs = SIMD[DType.float16, tiles * 2](0)
                # Every lane must participate. Pad reads, skip excess stores.
                comptime for t in range(tiles):
                    comptime for j in range(2):
                        comptime if buffers:
                            var row = fc + t * 8 + j
                            var idx = step * 256 + row * 8 if blocked else row * pitch + step * 8
                            inputs[t * 2 + j] = tile.unsafe_load(offset + idx + fm)
                        else:
                            var token = min(col + t * 8 + j, n - 1)
                            inputs[t * 2 + j] = Float16(x.unsafe_load(token * 2560 + pos))
                comptime for r in range(rows):
                    var w = weights.unsafe_offset(((first + 8 * r) * 10 + block) * 144)
                    var bits = w.unsafe_load[width=2](16 + pair * 32 + (step % 4) * 8 + fc)
                    var q = (bits & 15) if step < 4 else (bits >> 4)
                    comptime ix = r * 2 + step // 4
                    var deq = q.cast[DType.float32]() * a[ix] - b[ix]
                    comptime for t in range(tiles):
                        comptime o = (r * tiles + t) * 2
                        var v = mma(deq.cast[DType.float16](), inputs[t * 2], inputs[t * 2 + 1],
                                    acc[o], acc[o + 1])
                        acc[o] = v[0]
                        acc[o + 1] = v[1]
            comptime if buffers == 1:
                barrier()
    comptime for t in range(tiles):
        comptime for j in range(2):
            var token = col + t * 8 + j
            if token < n:
                comptime for r in range(rows):
                    y.unsafe_store(token * 9216 + first + r * 8,
                                   acc[(r * tiles + t) * 2 + j])


def tile16(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[2, 1](w, x, y, n)


def tile32(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 1](w, x, y, n)


def wide16(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 2](w, x, y, n)


def wide32(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 4](w, x, y, n)


def shared(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 2, 1](w, x, y, n)


def padded(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 2, 1, 8](w, x, y, n)


def ping(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 2, 2, 8](w, x, y, n)


def block8(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 2, 1, 0, True](w, x, y, n)


def block8x2(w: Bytes, x: Input, y: Output, n: Int32):
    matmul[4, 2, 2, 0, True](w, x, y, n)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[tile16]()
    _ = ctx.compile_function[tile32]()
    _ = ctx.compile_function[wide16]()
    _ = ctx.compile_function[wide32]()
    _ = ctx.compile_function[shared]()
    _ = ctx.compile_function[padded]()
    _ = ctx.compile_function[ping]()
    _ = ctx.compile_function[block8]()
    _ = ctx.compile_function[block8x2]()
