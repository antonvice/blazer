"""Decode eight rows per SIMD group from the original packed QTIP tape."""
from max.gpu.host import DeviceContext
from qtip import Codes, Input, F, Out, stream


def w26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 8, True, False, True](w, x, s, m, y, k, level, stride, lut)


def x26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 8, True, True, True](w, x, s, m, y, k, level, stride, lut)


def y26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 8, True, False, False](w, x, s, m, y, k, level, stride, lut)


def w46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 8, True, False, True](w, x, s, m, y, k, level, stride, lut)


def x46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 8, True, True, True](w, x, s, m, y, k, level, stride, lut)


def y46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 8, True, False, False](w, x, s, m, y, k, level, stride, lut)


def w47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 8, True, False, True](w, x, s, m, y, k, level, stride, lut)


def x47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 8, True, True, True](w, x, s, m, y, k, level, stride, lut)


def y47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 8, True, False, False](w, x, s, m, y, k, level, stride, lut)


def w48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 8, True, False, True](w, x, s, m, y, k, level, stride, lut)


def x48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 8, True, True, True](w, x, s, m, y, k, level, stride, lut)


def y48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 8, True, False, False](w, x, s, m, y, k, level, stride, lut)


def fastx26(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[2, 6, 8, True, True, True, False, True](w, x, s, m, y, k, level, stride, lut)


def fastx46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 8, True, True, True, False, True](w, x, s, m, y, k, level, stride, lut)


def fastx47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 8, True, True, True, False, True](w, x, s, m, y, k, level, stride, lut)


def fastx48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 8, True, True, True, False, True](w, x, s, m, y, k, level, stride, lut)


def fastw46(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 6, 8, True, False, True, False, True](w, x, s, m, y, k, level, stride, lut)


def fastw47(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 7, 8, True, False, True, False, True](w, x, s, m, y, k, level, stride, lut)


def fastw48(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream[4, 8, 8, True, False, True, False, True](w, x, s, m, y, k, level, stride, lut)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[w26]()
    _ = ctx.compile_function[x26]()
    _ = ctx.compile_function[y26]()
    _ = ctx.compile_function[w46]()
    _ = ctx.compile_function[x46]()
    _ = ctx.compile_function[y46]()
    _ = ctx.compile_function[w47]()
    _ = ctx.compile_function[x47]()
    _ = ctx.compile_function[y47]()
    _ = ctx.compile_function[w48]()
    _ = ctx.compile_function[x48]()
    _ = ctx.compile_function[y48]()
    _ = ctx.compile_function[fastx26]()
    _ = ctx.compile_function[fastx46]()
    _ = ctx.compile_function[fastx47]()
    _ = ctx.compile_function[fastx48]()
    _ = ctx.compile_function[fastw46]()
    _ = ctx.compile_function[fastw47]()
    _ = ctx.compile_function[fastw48]()
