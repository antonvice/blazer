// Generate short-lived Mojo entry points for the projection sweep.
import {readFileSync,writeFileSync} from 'node:fs'
const d=process.argv[2], q=readFileSync(d+'/old/qtip.mojo','utf8')
let src=q.slice(0,q.indexOf('@always_inline\ndef stream['))
let main='def main() raises:\n    var ctx = DeviceContext()\n'
const variants=process.argv.slice(3)
for(const name of variants){
  let f=q.slice(q.indexOf('@always_inline\ndef stream['),q.indexOf('def s26('))
    .replace('def stream[','def stream_'+name+'[')
  if(name.includes('read'))f=f.replace('var u = window[v, bits](p, bit & 15)',`var u = SIMD[DType.uint32, 4](0)
            comptime for t in range(4):
                comptime if v == 2:
                    var left = extract[2, 6, 2*t](p, 0)
                    var right = extract[2, 6, 2*t+1](p, 0)
                    var table = lut.unsafe_bitcast[UInt16]()
                    u[t] = UInt32(table.unsafe_load(65536+Int(left))) | (UInt32(table.unsafe_load(65536+Int(right))) << 16)
                else:
                    var state = extract[4, bits, t](p, Int(bit & 15))
                    u[t] = lut.unsafe_bitcast[UInt32]().unsafe_load(65536+Int(state))`)
  if(name.includes('dot'))f=f.replace(`comptime for b in range(8):
                        dots[j] += a[2*b+z] * Float32(h[b])`,`comptime for block in range(2):
                        var left = SIMD[DType.float32,4](0)
                        var right = SIMD[DType.float32,4](0)
                        comptime for b in range(4):
                            left[b] = a[block*8+2*b+z]
                            right[b] = Float32(h[4*block+b])
                        dots[j] += external_call["air.dot.v4f32",Float32](left,right)`)
  if(name.includes('vec'))f=f.replace(`comptime for j in range(rows):
            comptime off = j % pairs + j // pairs * 9216 if fuse else j
            dots[j] = (dots[j] * level + m.unsafe_load(1)) * s.unsafe_load(Int(r) + off) * m.unsafe_load()`,`comptime for group in range(rows // 4):
            comptime off = group * 9216 if fuse else group * 4
            var scale = s.unsafe_load[width=4,alignment=4](Int(r)+off)
            comptime for j in range(4):
                dots[4*group+j] = (dots[4*group+j] * level + m.unsafe_load(1)) * scale[j] * m.unsafe_load()`)
    .replace('comptime for j in range(pairs):','var out=SIMD[DType.float32,pairs](0)\n            comptime for j in range(pairs):')
    .replace('y.unsafe_store(Int(r) + j, swiglu(dots[j], dots[j + pairs], lut))','out[j] = swiglu(dots[j],dots[j+pairs],lut)\n            y.unsafe_store[alignment=pairs](Int(r),out)')
    .replace(/        else:\n            comptime for j in range\(rows\):\n                comptime if residual:[\s\S]+$/,'        else:\n            y.unsafe_store[alignment=rows](Int(r),dots)\n\n')
  if(name.includes('fixed'))f=f.replaceAll('UInt32(k)','UInt32(2560)').replace('while c < UInt32(2560):','for _ in range(5):')
  if(name.includes('pair'))f=f.replace('var dots =','var part = SIMD[DType.float32, rows](0)\n    var dots =').replace('dots[j] += a[2*b+z] * Float32(h[b])','comptime if z == 0:\n                            dots[j] += a[2*b] * Float32(h[b])\n                        else:\n                            part[j] += a[2*b+1] * Float32(h[b])').replace('    comptime for j in range(rows):\n        # For K','    dots += part\n    comptime for j in range(rows):\n        # For K')
  if(name.includes('stride'))f=f.replaceAll('UInt32(stride)','UInt32(962 if v == 2 else (((16 + 15 * bits)*40 + 127) // 128)*16)')
  if(name.includes('bits'))f=f.replace('var u = window[v, bits](p, bit & 15)',`var u = SIMD[DType.uint32, 4](0)
            var rawbits = bitcast[DType.uint64,1](p) >> UInt64(bit & 15)
            comptime for t in range(4):
                comptime if v == 2:
                    var left = UInt32(rawbits >> UInt64(42-12*t)) & 65535
                    var right = UInt32(rawbits >> UInt64(36-12*t)) & 65535
                    u[t] = biased((folded(left) & 65535) | (folded(right)<<16))
                else:
                    var state = UInt32(rawbits >> UInt64((3-t)*bits)) & 65535
                    u[t] = biased(folded(state))`)
  if(name.includes('half'))f=f.replace('Int(c)).cast[DType.float32]()','Int(c)).cast[DType.float16]()')
    .replace('correction += a.reduce_add()', 'correction += a.cast[DType.float32]().reduce_add()')
    .replace('(a * signed','(a.cast[DType.float32]() * signed').replace('a[2*b+z] *','Float32(a[2*b+z]) *')
  if(name.includes('fma'))f=f.replace('dots[j] += a[2*b+z] * Float32(h[b])','dots[j] = external_call["air.fma.f32",Float32](a[2*b+z], Float32(h[b]), dots[j])')
  if(name.includes('sum'))f=f.replace('var dots =','var buckets = SIMD[DType.float32,rows*4](0)\n    var dots =').replace('dots[j] += a[2*b+z] * Float32(h[b])','buckets[4*j+b%4] += a[2*b+z] * Float32(h[b])').replace('        # For K','        comptime for t in range(4):\n            dots[j] += buckets[j*4+t]\n        # For K')
  src+=f
  for(const fmt of ['26','46','47','48'])for(const role of ['w','x']){
    const id=name+role+fmt
    src+='\ndef '+id+'(w: Codes, x: Input, s: F, m: F, y: Out, k: Int32, level: Float32, stride: Int32, lut: Input):\n    stream_'+name+'['+fmt[0]+', '+fmt[1]+', 8, True, '+(role==='x'?'True':'False')+', True](w,x,s,m,y,k,level,stride,lut)\n\n'
    main+='    _ = ctx.compile_function['+id+']()\n'
  }
}
writeFileSync(d+'/test/pulse.mojo',src+main)
