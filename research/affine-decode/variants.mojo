from affine_decode import gemv
from affine import Words, BF, In, Out
from max.gpu.host import DeviceContext


def qp2(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[2, False, False, False](w, s, b, x, y, lut, k)


def qp4(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[4, False, False, False](w, s, b, x, y, lut, k)


def qp8(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[8, False, False, False](w, s, b, x, y, lut, k)


def qg2(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[2, True, False, False](w, s, b, x, y, lut, k)


def qg4(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[4, True, False, False](w, s, b, x, y, lut, k)


def qg8(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[8, True, False, False](w, s, b, x, y, lut, k)


def qr2(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[2, False, True, False](w, s, b, x, y, lut, k)


def qr4(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[4, False, True, False](w, s, b, x, y, lut, k)


def qr8(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[8, False, True, False](w, s, b, x, y, lut, k)


def hp2(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[2, False, False, True](w, s, b, x, y, lut, k)


def hp4(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[4, False, False, True](w, s, b, x, y, lut, k)


def hg2(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[2, True, False, True](w, s, b, x, y, lut, k)


def hg8(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[8, True, False, True](w, s, b, x, y, lut, k)


def hr2(w: Words, s: BF, b: BF, x: In, y: Out, lut: BF, k: Int32):
    gemv[2, False, True, True](w, s, b, x, y, lut, k)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[qp2]()
    _ = ctx.compile_function[qp4]()
    _ = ctx.compile_function[qp8]()
    _ = ctx.compile_function[qg2]()
    _ = ctx.compile_function[qg4]()
    _ = ctx.compile_function[qg8]()
    _ = ctx.compile_function[qr2]()
    _ = ctx.compile_function[qr4]()
    _ = ctx.compile_function[qr8]()
    _ = ctx.compile_function[hp2]()
    _ = ctx.compile_function[hp4]()
    _ = ctx.compile_function[hg2]()
    _ = ctx.compile_function[hg8]()
    _ = ctx.compile_function[hr2]()
