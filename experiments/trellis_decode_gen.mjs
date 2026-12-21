// Generate temporary Mojo entry points for one-off layout sweeps.
import fs from 'node:fs'
const [src,out,...ids]=process.argv.slice(2)
const q=fs.readFileSync(src,'utf8')
const start=q.indexOf('@always_inline\ndef stream['),end=q.indexOf('def s26(')
let text=q.slice(0,start),main='def main() raises:\n    var ctx = DeviceContext()\n'
for(const name of ids){
 let f=q.slice(start,end).replace('def stream[','def stream_'+name+'[')
 const split=name.includes('split'),half=name.includes('half'),integer=name.includes('intsum')
 if(half)f=f.replace('Int(c)).cast[DType.float32]()','Int(c)).cast[DType.float16]()')
  .replace('correction += a.reduce_add()', 'correction += a.cast[DType.float32]().reduce_add()')
  .replace('(a * signed','(a.cast[DType.float32]() * signed')
  .replace('a[2*b+z] *','Float32(a[2*b+z]) *')
 if(split)f=f.replace('var correction =','var odd = SIMD[DType.float32, rows](0)\n    var correction =')
  .replace('dots[j] += a[2*b+z] * Float32(h[b])', 'comptime if z == 0:\n                            dots[j] += a[2*b] * Float32(h[b])\n                        else:\n                            odd[j] += a[2*b+1] * Float32(h[b])')
  .replace('    comptime for j in range(rows):\n        # For K','    dots += odd\n    comptime for j in range(rows):\n        # For K')
 if(integer)f=f.replace('external_call["air.simd_sum.f32", Float32](dots[j])','Float32(external_call["air.simd_sum.i32", Int32](Int32(dots[j])))')
 if(name.includes('bits'))f=f.replace('var u = window[v, bits](p, bit & 15)',`var u = SIMD[DType.uint32, 4](0)
            var w2 = bitcast[DType.uint32, 2](p)
            comptime if v == 2:
                comptime for t in range(4):
                    comptime d = 36 - 12*t
                    var x0 = w2[d // 32] >> UInt32(d % 32)
                    comptime if d > 10 and d < 32:
                        x0 |= w2[1] << UInt32(32 - d)
                    u[t] = biased((folded((x0 >> 6) & 65535) & 65535) | (folded(x0 & 65535) << 16))
            else:
                u = window[v,bits](p, bit & 15)`)
 if(name.includes('raw'))f=f.replaceAll('0x00ff00ff','0x007f007f')
 if(name.includes('byte'))f=f.replace(/            comptime if half:[\s\S]+?        c \+= 512/, `            var weight = bitcast[DType.uint8,16](u)
            comptime for b in range(16):
                dots[j] += a[b] * (Float32(weight[b]) - 54)
        c += 512`).replaceAll('comptime if center:', 'comptime if False:')
 if(name.includes('group')) f=f.replace('comptime if center:\n            correction += a.reduce_add()', 'comptime if not center:\n            correction = a.reduce_add() * 1078\n        else:\n            correction += a.reduce_add()')
  .replace('comptime if not center:\n                        h -= 1078','')
  .replace('        c += 512','        comptime if not center:\n            dots -= correction\n        c += 512')
 if(name.includes('wide'))f=f.replace(/        var bit: UInt32[\s\S]+?        var a = x/, '        var a = x')
  .replace(/            var p = w[\s\S]+?            comptime if half:/, `            var off16 = ((r + UInt32(off)) * UInt32(k) + c) >> 2
            var p = w.unsafe_load[width=4,alignment=8](Int(off16))
            var u = SIMD[DType.uint32, 4](0)
            comptime if v == 2:
                u = window[2,6](p, 0)
            else:
                comptime for t in range(4):
                    u[t] = biased(folded(UInt32(p[t])))
            comptime if half:`)
 if(name.includes('pair'))f=f.replace('dots[j] += a[2*b+z] * Float32(h[b])','dots[j] = external_call["air.fma.f32", Float32](a[2*b+z],Float32(h[b]),dots[j])')
 if(name.includes('lane'))f=f.replace('var a = x.unsafe_load[width=16, alignment=16](Int(c)).cast[DType.float32]()','var a = x.unsafe_load[width=16, alignment=16](Int(c))')
    .replace('correction += a.reduce_add()', 'correction += a.cast[DType.float32]().reduce_add()')
    .replace('(a * signed','(a.cast[DType.float32]() * signed').replace('a[2*b+z] *','Float32(a[2*b+z]) *')
 // shift was a no-op on centered kernels and cleared residual flag checks elsewhere.
 if(name==='shift')f=f.replace('comptime if residual and center:', 'comptime if not center:')
 if(name.includes('short'))f=f.replace('lane << 4','lane << 3').replace('c - 16','c - 8').replace('(12 - ((c','(14 - ((c')
    .replace('width=16, alignment=16','width=8, alignment=8')
    .replace('var u = window[v, bits](p, bit & 15)',`var u = SIMD[DType.uint32, 2](0)
            var w2 = bitcast[DType.uint32, 2](p)
            var sh = bit & 15
            var lo = (w2[0] >> sh) | ((w2[1] << (31-sh)) << 1)
            comptime if v == 2:
                var hi = w2[1] >> sh
                var high = (lo >> 12) | (hi << 20)
                u[0] = biased((folded((high >> 6) & 65535) & 65535) | (folded(high & 65535) << 16))
                u[1] = biased((folded((lo >> 6) & 65535) & 65535) | (folded(lo & 65535) << 16))
            else:
                u[0] = biased(folded((lo >> UInt32(bits)) & 65535))
                u[1] = biased(folded(lo & 65535))`)
    .replace('DType.float16, 8','DType.float16, 4').replace('in range(8):','in range(4):').replace('DType.int8, 16','DType.int8, 8').replace('c += 512','c += 256')
 if(name.includes('early'))f=f.replace('comptime if not center:\n                        h -= 1078','')
   .replace('comptime if center:\n            correction += a.reduce_add()', 'correction += a.reduce_add()')
   .replace('comptime if residual and center:', 'comptime if not center:')
   .replace('comptime if center:\n            dots[j] -= correction * 1078','dots[j] -= correction * 1078')

 if(name.includes('big'))f=f.replace('comptime off = j % 2 + j // 2 * 9216 if fuse else j','comptime off = j % 4 + j // 4 * 9216 if fuse else j')
   .replace('comptime off = j % 2 + j // 2 * 9216 if fuse else j','comptime off = j % 4 + j // 4 * 9216 if fuse else j')
   .replace('comptime for j in range(2):','comptime for j in range(4):').replace('dots[j + 2]','dots[j + 4]')
 if(name.includes('narrow'))f=f.replaceAll('j % 2 + j // 2 * 9216','j * 9216').replace('comptime for j in range(2):','comptime for j in range(1):').replace('dots[j + 2]','dots[j + 1]')
 if(name.includes('maxrows'))f=f.replaceAll('j % 2 + j // 2 * 9216','j % 8 + j // 8 * 9216').replace('comptime for j in range(2):','comptime for j in range(8):').replace('dots[j + 2]','dots[j + 8]')
 text+=f
 for(let p of 'icv')for(let suffix of ['26','46','47','48']){
    const fn=name+p+suffix
    const args=[...suffix,name.includes('maxrows')?16:name.includes('big')?8:name.includes('narrow')?2:4,'True',p==='c'?'True':'False',p==='v'?'False':'True']
    text+=`def ${fn}(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):
    stream_${name}[${args.join(', ')}](w, x, s, m, y, k, level, stride, lut)\n\n\n`
    main+='    _ = ctx.compile_function['+fn+']()\n'
 }
}
fs.writeFileSync(out,text+main)
