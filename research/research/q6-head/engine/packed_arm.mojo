"""Four interleaved GGML Q4_0 rows, eight packed bytes per row per stripe."""
from std.math import fma
from std.memory import bitcast
from std.sys.intrinsics import llvm_intrinsic
from std.sys import inlined_assembly
from kernels import Bytes, Output, I8x16, I32x4, F32x4, dot, scale


def broadcast8(p: Bytes, offset: Int) -> I8x16:
    var bits = p.unsafe_offset(offset).unsafe_bitcast[Int64]().unsafe_load[alignment=1]()
    return bitcast[DType.int8, 16](SIMD[DType.int64, 2](bits))


def tile[groups: Int](blocks: Int, weights: Bytes, x: Bytes, y: Output):
    var acc = Array[F32x4, groups](fill=F32x4(0))
    for b in range(blocks):
        var xb = x.unsafe_offset(b * 34)
        var x0 = broadcast8(xb, 2)
        var x1 = broadcast8(xb, 10)
        var x2 = broadcast8(xb, 18)
        var x3 = broadcast8(xb, 26)
        var dx = scale(xb)
        comptime for g in range(groups):
            var wb = weights.unsafe_offset((g * blocks + b) * 72)
            var p = wb.unsafe_bitcast[Int8]()
            var p0 = p.unsafe_load[width=16](8)
            var p1 = p.unsafe_load[width=16](24)
            var p2 = p.unsafe_load[width=16](40)
            var p3 = p.unsafe_load[width=16](56)
            var lo = dot(dot(I32x4(0), (p0 << 4) >> 4, x0), (p2 << 4) >> 4, x1)
            var hi = dot(dot(I32x4(0), (p1 << 4) >> 4, x0), (p3 << 4) >> 4, x1)
            lo = dot(dot(lo, p0 >> 4, x2), p2 >> 4, x3)
            hi = dot(dot(hi, p1 >> 4, x2), p3 >> 4, x3)
            var totals = llvm_intrinsic[
                "llvm.aarch64.neon.addp.v4i32", I32x4, has_side_effect=False
            ](lo, hi)
            var scales = wb.unsafe_bitcast[Float16]().unsafe_load[width=4]().cast[DType.float32]()
            acc[g] = fma(totals.cast[DType.float32](), scales * dx, acc[g])
    comptime for g in range(groups):
        y.unsafe_store(g * 4, acc[g])


@export("lab_packed_q4")
def packed(n: Int32, out_ptr: Output, w: Bytes, x: Bytes, cols: Int32) abi("C"):
    var blocks = Int(n) // 32
    var groups = Int(cols) // 4
    for pair in range(groups // 2):
        tile[2](blocks, w.unsafe_offset(pair * blocks * 144), x, out_ptr.unsafe_offset(pair * 8))
    if groups % 2:
        var last = groups - 1
        tile[1](blocks, w.unsafe_offset(last * blocks * 72), x, out_ptr.unsafe_offset(last * 4))


def pair_dot_sums(a: I32x4, b: I32x4) -> I32x4:
    return llvm_intrinsic["llvm.aarch64.neon.addp.v4i32", I32x4, has_side_effect=False](a, b)


def k_scale[upper: Bool, minimum: Bool](p: Bytes) -> I32x4:
    """Each 12-byte field describes 8 six-bit scales and 8 six-bit minima."""
    var base = p.unsafe_load[width=4](4 if minimum else 0)
    comptime if upper:
        var extra = p.unsafe_load[width=4](8)
        comptime if minimum:
            extra = extra >> 4
        return ((extra & 15) | ((base >> 6) << 4)).cast[DType.int32]()
    else:
        return (base & 63).cast[DType.int32]()


def affine_k_tile[bits: Int](blocks: Int, w: Bytes, x: Bytes, out_ptr: Output):
    comptime block_size = 1152 if bits == 4 else 1408
    comptime quant_offset = 128 if bits == 4 else 384
    var sums = Array[F32x4, 2](fill=F32x4(0))
    for block in range(blocks):
        var wb = w.unsafe_offset(block * block_size)
        var xb = x.unsafe_offset(block * 292)
        var dx = xb.unsafe_bitcast[Float32]().unsafe_load()
        var bsums = xb.unsafe_offset(260).unsafe_bitcast[Int16]()
        var biases = Array[I32x4, 2](fill=I32x4(0))
        for sb in range(4):
            var low = Array[I32x4, 4](fill=I32x4(0))
            var high = Array[I32x4, 4](fill=I32x4(0))
            comptime for stripe in range(4):
                var xl = broadcast8(xb, 4 + sb * 64 + stripe * 8)
                var xh = broadcast8(xb, 36 + sb * 64 + stripe * 8)
                comptime for pair in range(4):
                    comptime offset = stripe * 64 + pair * 16
                    var q = wb.unsafe_load[width=16](quant_offset + sb * 256 + offset)
                    var lo = q & 15
                    var hi = q >> 4
                    comptime if bits == 5:
                        var flags = wb.unsafe_load[width=16](128 + offset) >> UInt8(sb * 2)
                        lo |= (flags & 1) << 4
                        hi |= (flags & 2) << 3
                    low[pair] = dot(low[pair], lo.cast[DType.int8](), xl)
                    high[pair] = dot(high[pair], hi.cast[DType.int8](), xh)
            var scales = wb.unsafe_offset(32 + sb * 24)
            var next_scales = scales.unsafe_offset(12)
            var bl = Int32(bsums.unsafe_load(sb * 4)) + Int32(bsums.unsafe_load(sb * 4 + 1))
            var bh = Int32(bsums.unsafe_load(sb * 4 + 2)) + Int32(bsums.unsafe_load(sb * 4 + 3))
            comptime for g in range(2):
                var ds = wb.unsafe_bitcast[Float16]().unsafe_load[width=4](g * 4).cast[DType.float32]() * dx
                var sl = pair_dot_sums(low[g * 2], low[g * 2 + 1]) * k_scale[g == 1, False](scales)
                var sh = pair_dot_sums(high[g * 2], high[g * 2 + 1]) * k_scale[g == 1, False](next_scales)
                sums[g] = fma(sl.cast[DType.float32](), ds, sums[g])
                sums[g] = fma(sh.cast[DType.float32](), ds, sums[g])
                var bias = k_scale[g == 1, True](scales) * bl + k_scale[g == 1, True](next_scales) * bh
                comptime if bits == 5:
                    var dm = wb.unsafe_bitcast[Float16]().unsafe_load[width=4](8 + g * 4).cast[DType.float32]() * dx
                    sums[g] -= bias.cast[DType.float32]() * dm
                else:
                    biases[g] += bias
        comptime if bits == 4:
            comptime for g in range(2):
                var dm = wb.unsafe_bitcast[Float16]().unsafe_load[width=4](8 + g * 4).cast[DType.float32]() * dx
                sums[g] -= biases[g].cast[DType.float32]() * dm
    out_ptr.unsafe_store(0, sums[0])
    out_ptr.unsafe_store(4, sums[1])


def symmetric_k_tile(blocks: Int, w: Bytes, x: Bytes, out_ptr: Output):
    var sums = Array[F32x4, 2](fill=F32x4(0))
    for block in range(blocks):
        var wb = w.unsafe_offset(block * 1680)
        var xb = x.unsafe_offset(block * 292)
        var dx = xb.unsafe_bitcast[Float32]().unsafe_load()
        var total = Array[I32x4, 2](fill=I32x4(0))
        for half in range(2):
            for sb in range(4):
                var low = Array[I32x4, 4](fill=I32x4(0))
                var high = Array[I32x4, 4](fill=I32x4(0))
                comptime for stripe in range(2):
                    var xl = broadcast8(xb, 4 + half * 128 + sb * 16 + stripe * 8)
                    var xh = broadcast8(xb, 68 + half * 128 + sb * 16 + stripe * 8)
                    comptime for pair in range(4):
                        comptime offset = stripe * 64 + pair * 16
                        var q = wb.unsafe_load[width=16](144 + half * 512 + sb * 128 + offset)
                        var f = wb.unsafe_load[width=16](1168 + half * 256 + (sb % 2) * 128 + offset) >> UInt8((sb // 2) * 2)
                        var lo = ((q & 15) | ((f & 3) << 4)).cast[DType.int8]() - 32
                        var hi = ((q >> 4) | (f & 48)).cast[DType.int8]() - 32
                        low[pair] = dot(low[pair], lo, xl)
                        high[pair] = dot(high[pair], hi, xh)
                comptime for g in range(2):
                    var scales = wb.unsafe_offset(16 + (half * 8 + sb) * 8 + g * 4).unsafe_bitcast[Int8]()
                    total[g] += pair_dot_sums(low[g * 2], low[g * 2 + 1]) * scales.unsafe_load[width=4]().cast[DType.int32]()
                    total[g] += pair_dot_sums(high[g * 2], high[g * 2 + 1]) * scales.unsafe_load[width=4](32).cast[DType.int32]()
        comptime for g in range(2):
            var ds = wb.unsafe_bitcast[Float16]().unsafe_load[width=4](g * 4).cast[DType.float32]() * dx
            # Preserve the two FP32 roundings used by the reference Q6_K kernel.
            var product = inlined_assembly["fmul.4s $0, $1, $2", F32x4, constraints="=w,w,w", has_side_effect=False](ds, total[g].cast[DType.float32]())
            sums[g] += product
    out_ptr.unsafe_store(0, sums[0])
    out_ptr.unsafe_store(4, sums[1])


@export("lab_packed_k")
def packed_k(bits: Int32, n: Int32, out_ptr: Output, w: Bytes, x: Bytes, cols: Int32) abi("C"):
    var blocks = Int(n) // 256
    for tile_index in range(Int(cols) // 8):
        var tile_out = out_ptr.unsafe_offset(tile_index * 8)
        var block_index = tile_index * blocks
        if bits == 4:
            affine_k_tile[4](blocks, w.unsafe_offset(block_index * 1152), x, tile_out)
        elif bits == 5:
            affine_k_tile[5](blocks, w.unsafe_offset(block_index * 1408), x, tile_out)
        else:
            symmetric_k_tile(blocks, w.unsafe_offset(block_index * 1680), x, tile_out)


@export("lab_packed_q8")
def packed_q8(n: Int32, out_ptr: Output, w: Bytes, x: Bytes, cols: Int32) abi("C"):
    """Decode four interleaved weight rows with one set of Q8 activation loads."""
    var blocks = Int(n) // 32
    for group in range(Int(cols) // 4):
        var acc = F32x4(0)
        for b in range(blocks):
            var wb = w.unsafe_offset((group * blocks + b) * 136)
            var xb = x.unsafe_offset(b * 34)
            var q = wb.unsafe_offset(8).unsafe_bitcast[Int8]()
            var left = I32x4(0)
            var right = I32x4(0)
            comptime for stripe in range(4):
                var act = broadcast8(xb, 2 + stripe * 8)
                left = dot(left, q.unsafe_load[width=16](stripe * 32), act)
                right = dot(right, q.unsafe_load[width=16](stripe * 32 + 16), act)
            var ds = wb.unsafe_bitcast[Float16]().unsafe_load[width=4]().cast[DType.float32]() * scale(xb)
            acc = fma(pair_dot_sums(left, right).cast[DType.float32](), ds, acc)
        out_ptr.unsafe_store(group * 4, acc)


@export("lab_q6_expanded")
def expanded_q6_head(n: Int32, out_ptr: Output, w: Bytes, x: Bytes, rows: Int32) abi("C"):
    var nb = Int(n) // 256
    for tile in range(Int(rows)//8):
        var sums = Array[F32x4, 2](fill=F32x4(0))
        for b in range(nb):
            var wb = w.unsafe_offset((tile*nb+b)*2192)
            var xb = x.unsafe_offset(b*292)
            var total = Array[I32x4, 2](fill=I32x4(0))
            for group in range(16):
                var acc = Array[I32x4, 2](fill=I32x4(0))
                var act = xb.unsafe_offset(4+group*16).unsafe_bitcast[Int32]()
                comptime for word in range(4):
                    var q8 = bitcast[DType.int8, 16](I32x4(act.unsafe_load[alignment=1](word)))
                    comptime for g in range(2):
                        var q = wb.unsafe_offset(144+group*128+word*32+g*16).unsafe_bitcast[Int8]().unsafe_load[width=16]()
                        acc[g] = dot(acc[g], q, q8)
                comptime for g in range(2):
                    var scale = wb.unsafe_offset(16+group*8+g*4).unsafe_bitcast[Int8]().unsafe_load[width=4]().cast[DType.int32]()
                    total[g] += acc[g]*scale
            var dx = xb.unsafe_bitcast[Float32]().unsafe_load()
            comptime for g in range(2):
                var ds = wb.unsafe_bitcast[Float16]().unsafe_load[width=4](g*4).cast[DType.float32]()*dx
                var product = inlined_assembly["fmul.4s $0, $1, $2", F32x4, constraints="=w,w,w", has_side_effect=False](ds,total[g].cast[DType.float32]())
                sums[g] += product
        comptime for g in range(2):
            out_ptr.unsafe_store(tile*8+g*4,sums[g])
