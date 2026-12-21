"""Vary the Apple SIMD-group tile and the order of prompt blocks."""
from affine_panel import panel
from affine import Words, BF, In, Out
from max.gpu.host import DeviceContext


def bigSquare(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    panel[4, 4, True, False, False](w,s,b,x,y,k,n,m)


def nativeDeep(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    panel[2, 4, True, False, False](w,s,b,x,y,k,n,m)


def walk(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    panel[4, 2, False, False, True](w,s,b,x,y,k,n,m)


def wideTall(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    panel[4, 2, True, True, False](w,s,b,x,y,k,n,m)


def walkSquare(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    panel[4, 4, True, False, True](w,s,b,x,y,k,n,m)


def wideDeep(w: Words, s: BF, b: BF, x: In, y: Out, k: Int32, n: Int32, m: Int32):
    panel[2, 4, True, True, False](w,s,b,x,y,k,n,m)


def main() raises:
    var ctx = DeviceContext()
    _ = ctx.compile_function[bigSquare]()
    _ = ctx.compile_function[nativeDeep]()
    _ = ctx.compile_function[walk]()
    _ = ctx.compile_function[wideTall]()
    _ = ctx.compile_function[walkSquare]()
    _ = ctx.compile_function[wideDeep]()
