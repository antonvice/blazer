"""Direct tape-2 GEMV. Decode a 16-column window with one aligned 8-byte load."""
from std.ffi import external_call
from std.memory import bitcast
from max.gpu import global_idx
from max.gpu.host import DeviceContext

comptime Codes = Pointer[UInt16, ImmUntrackedOrigin]
comptime Input = Pointer[Int8, ImmUntrackedOrigin]
comptime F = Pointer[Float32, ImmUntrackedOrigin]
comptime Signed = Pointer[Int8, MutUntrackedOrigin]
comptime Out = Pointer[Float32, MutUntrackedOrigin]


@always_inline
def folded(state: UInt32) -> UInt32:
    var x = state * 0xcfccb83f + 0x584b4aa3
    x = (x ^ (x >> 16)) * 0x85ebca6b
    return x ^ (x >> 16)


@always_inline
def biased(x: UInt32) -> UInt32:
    var pairs = x - 3 * ((x >> 2) & 0x33333333)
    var sums = (pairs + (pairs >> 4)) & 0x0f0f0f0f
    return (sums << 3) + ((3 * (x & 0x0f0f0f0f)) & 0x0f0f0f0f)


@always_inline
def start[v: Int, bits: Int](k: Int, c: Int) -> Int:
    comptime if v == 2:
        return (k - c - 16) * 3
    else:
        return (c // 64) * (16 + 15 * bits) + (12 - (c % 64) // 4) * bits


@always_inline
def extract[v: Int, bits: Int, j: Int](p: SIMD[DType.uint16, 4], bit: Int) -> UInt32:
    comptime b = (16 // v - 1 - j) * bits
    var shift = UInt32(b % 16 + (bit % 16))
    var state = (UInt32(p[b // 16]) | (UInt32(p[b // 16 + 1]) << 16)) >> shift
    comptime if v == 4 and b % 16 != 0:
        state |= UInt32(p[b // 16 + 2]) << (32 - shift)
    return state & 65535


@always_inline
def quad[v: Int, bits: Int, j: Int](p: SIMD[DType.uint16, 4], bit: Int) -> UInt32:
    # A connected tape state contributes just two bytes. Share the SWAR
    # field sums and dither across two adjacent states.
    comptime a = j * 4 // v
    var x = folded(extract[v, bits, a](p, bit))
    comptime if v == 2:
        x = (x & 65535) | (folded(extract[v, bits, a + 1](p, bit)) << 16)
    return biased(x)


@always_inline
def unpack[v: Int, bits: Int](w: Codes, dst: Signed, k: Int32, stride: Int32):
    # One coalesced store per lane. No tape traffic during the subsequent GEMVs.
    var i = global_idx.x * 16
    var bit = start[v, bits](Int(k), i % Int(k))
    var p = w.unsafe_load[width=4](i // Int(k) * Int(stride) // 2 + bit // 16)
    var words = SIMD[DType.uint32, 4](0)
    comptime for j in range(4):
        words[j] = quad[v, bits, j](p, bit)
    dst.unsafe_store[width=16, alignment=16](i, bitcast[DType.int8, 16](words) - 54)


def u26(w: Codes, dst: Signed, k: Int32, stride: Int32):
    unpack[2, 6](w, dst, k, stride)


def u46(w: Codes, dst: Signed, k: Int32, stride: Int32):
    unpack[4, 6](w, dst, k, stride)


def u47(w: Codes, dst: Signed, k: Int32, stride: Int32):
    unpack[4, 7](w, dst, k, stride)


def u48(w: Codes, dst: Signed, k: Int32, stride: Int32):
    unpack[4, 8](w, dst, k, stride)


@always_inline
def tape[v: Int, bits: Int, hashed: Bool = False, rows: Int = 1, center_once: Bool = False, paired: Bool = False](w: Codes, x: Input, scales: F, meta: F, y: Out,
                           k: Int32, level: Float32, stride: Int32, lut: Input):
    var l = global_idx.x % 32
    var r = global_idx.x // 32 * rows
    var dots = SIMD[DType.float32, rows](0)
    var correction = Float32(0)
    for c in range(l * 16, Int(k), 512):
        var bit = start[v, bits](Int(k), c)
        var a = x.unsafe_load[width=16, alignment=16](c).cast[DType.float32]()
        comptime if center_once:
            correction += a.reduce_add()
        comptime for row in range(rows):
            var p = w.unsafe_load[width=4]((r + row) * Int(stride) // 2 + bit // 16)
            comptime if paired:
                # Two bytes become two exact half values by setting the exponent.
                comptime for j in range(4):
                    var w4 = quad[v, bits, j](p, bit)
                    comptime for z in range(2):
                        var f = ((w4 >> UInt32(8 * z)) & 0x00ff00ff) | 0x64006400
                        var h = bitcast[DType.float16, 2](f) - 1078
                        dots[row] += a[4*j+z] * Float32(h[0])
                        dots[row] += a[4*j+z+2] * Float32(h[1])
            else:
                comptime for j in range(16 // v):
                    var state = extract[v, bits, j](p, bit)
                    comptime if hashed:
                        var word = biased(folded(state))
                        comptime for z in range(v):
                            var w8 = Float32((word >> UInt32(8 * z)) & 255)
                            comptime if center_once:
                                dots[row] += a[j * v + z] * w8
                            else:
                                dots[row] += a[j * v + z] * (w8 - 54)
                    else:
                        var weights = lut.unsafe_load[width=v, alignment=4](Int(state) * 4)
                        comptime for z in range(v):
                            dots[row] += a[j * v + z] * Float32(weights[z])
    comptime for row in range(rows):
        # Tape-2 has a constant bias. Remove it once per lane before reducing.
        comptime if center_once:
            dots[row] -= 54 * correction
        var dot = external_call["air.simd_sum.f32", Float32](dots[row])
        if l == 0:
            y.unsafe_store(r + row, (dot * level + meta.unsafe_load(1)) * scales.unsafe_load(r + row) * meta.unsafe_load())


def q26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[2, 6](w, x, s, m, y, k, level, stride, lut)


def q46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 6](w, x, s, m, y, k, level, stride, lut)


def q47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 7](w, x, s, m, y, k, level, stride, lut)


def q48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 8](w, x, s, m, y, k, level, stride, lut)


def h26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[2, 6, True](w, x, s, m, y, k, level, stride, lut)


def h46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 6, True](w, x, s, m, y, k, level, stride, lut)


def h47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 7, True](w, x, s, m, y, k, level, stride, lut)


def h48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 8, True](w, x, s, m, y, k, level, stride, lut)


def d26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[2, 6, True, 2](w, x, s, m, y, k, level, stride, lut)


def d46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 6, True, 2](w, x, s, m, y, k, level, stride, lut)


def d47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 7, True, 2](w, x, s, m, y, k, level, stride, lut)


def d48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 8, True, 2](w, x, s, m, y, k, level, stride, lut)


def f26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[2, 6, True, 4](w, x, s, m, y, k, level, stride, lut)


def f46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 6, True, 4](w, x, s, m, y, k, level, stride, lut)


def f47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 7, True, 4](w, x, s, m, y, k, level, stride, lut)


def f48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 8, True, 4](w, x, s, m, y, k, level, stride, lut)


def b26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[2, 6, True, 4, True](w, x, s, m, y, k, level, stride, lut)


def b46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 6, True, 4, True](w, x, s, m, y, k, level, stride, lut)


def b47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 7, True, 4, True](w, x, s, m, y, k, level, stride, lut)


def b48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 8, True, 4, True](w, x, s, m, y, k, level, stride, lut)


def l26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[2, 6, False, 4](w, x, s, m, y, k, level, stride, lut)


def l46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 6, False, 4](w, x, s, m, y, k, level, stride, lut)


def l47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 7, False, 4](w, x, s, m, y, k, level, stride, lut)


def l48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 8, False, 4](w, x, s, m, y, k, level, stride, lut)


def p26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[2, 6, True, 4, False, True](w, x, s, m, y, k, level, stride, lut)


def p46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 6, True, 4, False, True](w, x, s, m, y, k, level, stride, lut)


def p47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 7, True, 4, False, True](w, x, s, m, y, k, level, stride, lut)


def p48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    tape[4, 8, True, 4, False, True](w, x, s, m, y, k, level, stride, lut)


# Lane owns 16 columns, two or four rows share the activation vector.
# Keep tape arithmetic in 32 bits. The two-word window is shifted once per row.
@always_inline
def window[v: Int, bits: Int, wide: Bool = False](p: SIMD[DType.uint16, 4], shift: UInt32) -> SIMD[DType.uint32, 4]:
    var words = bitcast[DType.uint32, 2](p)
    var lo = words[0]
    var hi = words[1]
    var result = SIMD[DType.uint32, 4](0)
    comptime if wide and v == 4:
        # A single aligned bit window covers four overlapping 16-bit states.
        var tape = bitcast[DType.uint64, 1](p) >> UInt64(shift)
        comptime for j in range(4):
            var state = UInt32(tape >> UInt64((3-j)*bits)) & 65535
            result[j] = biased(folded(state))
    elif v == 4:
        lo = (lo >> shift) | ((hi << (31 - shift)) << 1)
        hi >>= shift
        comptime for j in range(4):
            comptime d = (3 - j) * bits
            var state = lo >> UInt32(d)
            comptime if d > 16:
                state |= hi << UInt32(32 - d)
            result[j] = biased(folded(state & 65535))
    else:
        # Connected 6-bit windows start on 16-bit boundaries.
        comptime for j in range(4):
            result[j] = quad[v, bits, j](p, 0)
    return result


@always_inline
def swiglu(up: Float32, gate: Float32, table: Input) -> Float32:
    var index = bitcast[DType.uint16](BFloat16(gate))
    var value = table.unsafe_bitcast[BFloat16]().unsafe_load(Int(index))
    return Float32(BFloat16(up) * value)


@always_inline
def stream[v: Int, bits: Int, rows: Int, half: Bool, fuse: Bool = False, center: Bool = False, residual: Bool = False, fast: Bool = False](
    w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input,
):
    comptime pairs = rows // 2
    # Quantized inputs are exact in FP16. Keep products and correction in FP32.
    comptime act = DType.float16 if fast and v == 2 else DType.float32
    var lane = UInt32(global_idx.x) & 31
    var r = (UInt32(global_idx.x) >> 5) * UInt32(rows)
    comptime if fuse:
        r >>= 1
    var c = lane << 4
    var dots = SIMD[DType.float32, rows](0)
    var correction = Float32(0)
    while c < UInt32(k):
        var bit: UInt32
        comptime if v == 2:
            bit = (UInt32(k) - c - 16) * 3
        else:
            bit = (c >> 6) * UInt32(16 + 15 * bits) + (12 - ((c & 63) >> 2)) * UInt32(bits)
        var start_word = r * (UInt32(stride) >> 1) + (bit >> 4)
        var a = x.unsafe_load[width=16, alignment=16](Int(c)).cast[act]()
        comptime if center:
            correction += a.cast[DType.float32]().reduce_add()
        comptime for j in range(rows):
            comptime off = j % pairs + j // pairs * 9216 if fuse else j
            var p = w.unsafe_load[width=4](Int(start_word + UInt32(off) * (UInt32(stride) >> 1)))
            var u = window[v, bits, fast](p, bit & 15)
            comptime if half:
                comptime for z in range(2):
                    var raw = ((u >> UInt32(z * 8)) & 0x00ff00ff) | 0x64006400
                    var h = bitcast[DType.float16, 8](raw)
                    comptime if not center:
                        h -= 1078
                    comptime for b in range(8):
                        comptime if fast and v == 2:
                            dots[j] += Float32(a[2*b+z]) * Float32(h[b])
                        else:
                            dots[j] += a.cast[DType.float32]()[2*b+z] * Float32(h[b])
            else:
                var signed = bitcast[DType.int8, 16](u) - 54
                dots[j] += (a.cast[DType.float32]() * signed.cast[DType.float32]()).reduce_add()
        c += 512
        comptime if residual and center:
            # Keep at most six 16-wide windows in the biased partial sum.
            if c >> 9 == 6 or c >> 9 == 12:
                dots -= correction * 1078
                correction = 0
    comptime for j in range(rows):
        # For K=2560 there are 80 integer products per lane, safely below 2**24.
        comptime if center:
            dots[j] -= correction * 1078
        dots[j] = external_call["air.simd_sum.f32", Float32](dots[j])
    if lane == 0:
        comptime for j in range(rows):
            comptime off = j % pairs + j // pairs * 9216 if fuse else j
            dots[j] = (dots[j] * level + m.unsafe_load(1)) * s.unsafe_load(Int(r) + off) * m.unsafe_load()
        comptime if fuse:
            comptime for j in range(pairs):
                y.unsafe_store(Int(r) + j, swiglu(dots[j], dots[j + pairs], lut))
        else:
            comptime for j in range(rows):
                comptime if residual:
                    var a = y.unsafe_load(Int(r) + j)
                    dots[j] = Float32(BFloat16(a + Float32(BFloat16(dots[j]))))
                y.unsafe_store(Int(r) + j, dots[j])


def s26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 2, False](w, x, s, m, y, k, level, stride, lut)


def s46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 2, False](w, x, s, m, y, k, level, stride, lut)


def s47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 2, False](w, x, s, m, y, k, level, stride, lut)


def s48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 2, False](w, x, s, m, y, k, level, stride, lut)


def t26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 4, False](w, x, s, m, y, k, level, stride, lut)


def t46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 4, False](w, x, s, m, y, k, level, stride, lut)


def t47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 4, False](w, x, s, m, y, k, level, stride, lut)


def t48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 4, False](w, x, s, m, y, k, level, stride, lut)


def v26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 4, True](w, x, s, m, y, k, level, stride, lut)


def v46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 4, True](w, x, s, m, y, k, level, stride, lut)


def v47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 4, True](w, x, s, m, y, k, level, stride, lut)


def v48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 4, True](w, x, s, m, y, k, level, stride, lut)


def a26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 4, True, True](w, x, s, m, y, k, level, stride, lut)


def a46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 4, True, True](w, x, s, m, y, k, level, stride, lut)


def a47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 4, True, True](w, x, s, m, y, k, level, stride, lut)


def a48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 4, True, True](w, x, s, m, y, k, level, stride, lut)


def c26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 4, True, True, True](w, x, s, m, y, k, level, stride, lut)


def c46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 4, True, True, True](w, x, s, m, y, k, level, stride, lut)


def c47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 4, True, True, True](w, x, s, m, y, k, level, stride, lut)


def c48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 4, True, True, True](w, x, s, m, y, k, level, stride, lut)


def i26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 4, True, False, True](w, x, s, m, y, k, level, stride, lut)


def i46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 4, True, False, True](w, x, s, m, y, k, level, stride, lut)


def i47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 4, True, False, True](w, x, s, m, y, k, level, stride, lut)


def i48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 4, True, False, True](w, x, s, m, y, k, level, stride, lut)


def r26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 4, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def r46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 4, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def r47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 4, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def r48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 4, True, False, False, True](w, x, s, m, y, k, level, stride, lut)


def o26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 4, True, False, True, True](w, x, s, m, y, k, level, stride, lut)


def o46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 4, True, False, True, True](w, x, s, m, y, k, level, stride, lut)


def o47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 4, True, False, True, True](w, x, s, m, y, k, level, stride, lut)


def o48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 4, True, False, True, True](w, x, s, m, y, k, level, stride, lut)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[u26]()
    _ = ctx.compile_function[u46]()
    _ = ctx.compile_function[u47]()
    _ = ctx.compile_function[u48]()
    _ = ctx.compile_function[q26]()
    _ = ctx.compile_function[q46]()
    _ = ctx.compile_function[q47]()
    _ = ctx.compile_function[q48]()
    _ = ctx.compile_function[h26]()
    _ = ctx.compile_function[h46]()
    _ = ctx.compile_function[h47]()
    _ = ctx.compile_function[h48]()
    _ = ctx.compile_function[d26]()
    _ = ctx.compile_function[d46]()
    _ = ctx.compile_function[d47]()
    _ = ctx.compile_function[d48]()
    _ = ctx.compile_function[f26]()
    _ = ctx.compile_function[f46]()
    _ = ctx.compile_function[f47]()
    _ = ctx.compile_function[f48]()
    _ = ctx.compile_function[b26]()
    _ = ctx.compile_function[b46]()
    _ = ctx.compile_function[b47]()
    _ = ctx.compile_function[b48]()
    _ = ctx.compile_function[l26]()
    _ = ctx.compile_function[l46]()
    _ = ctx.compile_function[l47]()
    _ = ctx.compile_function[l48]()
    _ = ctx.compile_function[p26]()
    _ = ctx.compile_function[p46]()
    _ = ctx.compile_function[p47]()
    _ = ctx.compile_function[p48]()
    _ = ctx.compile_function[s26]()
    _ = ctx.compile_function[s46]()
    _ = ctx.compile_function[s47]()
    _ = ctx.compile_function[s48]()
    _ = ctx.compile_function[t26]()
    _ = ctx.compile_function[t46]()
    _ = ctx.compile_function[t47]()
    _ = ctx.compile_function[t48]()
    _ = ctx.compile_function[v26]()
    _ = ctx.compile_function[v46]()
    _ = ctx.compile_function[v47]()
    _ = ctx.compile_function[v48]()
    _ = ctx.compile_function[a26]()
    _ = ctx.compile_function[a46]()
    _ = ctx.compile_function[a47]()
    _ = ctx.compile_function[a48]()
    _ = ctx.compile_function[c26]()
    _ = ctx.compile_function[c46]()
    _ = ctx.compile_function[c47]()
    _ = ctx.compile_function[c48]()
    _ = ctx.compile_function[i26]()
    _ = ctx.compile_function[i46]()
    _ = ctx.compile_function[i47]()
    _ = ctx.compile_function[i48]()
    _ = ctx.compile_function[r26]()
    _ = ctx.compile_function[r46]()
    _ = ctx.compile_function[r47]()
    _ = ctx.compile_function[r48]()
    _ = ctx.compile_function[o26]()
    _ = ctx.compile_function[o46]()
    _ = ctx.compile_function[o47]()
    _ = ctx.compile_function[o48]()
