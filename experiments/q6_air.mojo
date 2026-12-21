"""Q6_K vocabulary projection with shared weights across positions on Apple M4."""
from max.gpu import global_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives import warp

comptime Bytes = Pointer[UInt8, ImmUntrackedOrigin]
comptime Input = Pointer[Float32, ImmUntrackedOrigin]
comptime Output = Pointer[Float32, MutUntrackedOrigin]
comptime columns = 2560
comptime vocab = 248320
comptime blocks = columns // 256


@always_inline
def project[tokens: Int, tile: Int, width: Int, prescale: Bool = False](w: Bytes, x: Input, y: Output):
    # One lane reads width adjacent elements from each of four 32-value
    # subgroups. All four share the same bytes of high bits.
    comptime lanes = 64 // width
    var lane = global_idx.x & 31
    var row = (global_idx.x >> 5) * tile
    var half = (lane % lanes) // (lanes // 2)
    var col = (lane * width) & 31
    var acc = SIMD[DType.float32, tokens * tile](0)
    for b in range(lane // lanes, blocks, 32 // lanes):
        comptime for r in range(tile):
            var q = w.unsafe_offset(((row + r) * blocks + b) * 210)
            var d = Float32(q.unsafe_bitcast[Float16]().unsafe_load(104))
            var hi = q.unsafe_load[width=width](128 + half * 32 + col)
            var sc = q.unsafe_bitcast[Int8]().unsafe_offset(192 + half * 8 + col // 16)
            comptime for k in range(4):
                var low = q.unsafe_load[width=width](half * 64 + (k % 2) * 32 + col)
                var lo = low & 15 if k < 2 else low >> 4
                var upper = hi >> SIMD[DType.uint8, width](UInt8(2 * k))
                var bits = lo | ((upper & 3) << 4)
                var signed = bits.cast[DType.float32]() - 32
                var scale = Float32(sc.unsafe_load(2 * k)) * d
                comptime for t in range(tokens):
                    var offset = t * columns + b * 256 + half * 128 + k * 32 + col
                    var v = x.unsafe_load[width=width](offset)
                    comptime if prescale:
                        acc[r * tokens + t] += (v * (signed * scale)).reduce_add()
                    else:
                        acc[r * tokens + t] += (v * signed).reduce_add() * scale
    comptime for r in range(tile):
        comptime for t in range(tokens):
            var score = warp.sum(acc[r * tokens + t])
            if lane == 0:
                y.unsafe_store(t * vocab + row + r, score)


def pair4(w: Bytes, x: Input, y: Output):
    project[2, 1, 4](w, x, y)


def pair2(w: Bytes, x: Input, y: Output):
    project[2, 1, 2](w, x, y)


def tiled(w: Bytes, x: Input, y: Output):
    project[2, 2, 4](w, x, y)


def single(w: Bytes, x: Input, y: Output):
    project[1, 2, 4](w, x, y)


def four(w: Bytes, x: Input, y: Output):
    project[2, 4, 4](w, x, y)


def narrow(w: Bytes, x: Input, y: Output):
    project[2, 2, 2](w, x, y)


def compact(w: Bytes, x: Input, y: Output):
    project[2, 4, 2](w, x, y)


def first(w: Bytes, x: Input, y: Output):
    project[1, 4, 4](w, x, y)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[pair4]()
    _ = ctx.compile_function[pair2]()
    _ = ctx.compile_function[tiled]()
    _ = ctx.compile_function[single]()
    _ = ctx.compile_function[four]()
    _ = ctx.compile_function[narrow]()
    _ = ctx.compile_function[compact]()
    _ = ctx.compile_function[first]()
