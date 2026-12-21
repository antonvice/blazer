"""Move Q4_K scale extraction out of the GPU's token loop. No requantization."""
comptime Bytes = Pointer[UInt8, ImmUntrackedOrigin]
comptime Packed = Pointer[UInt8, MutUntrackedOrigin]


@export("lab_pack_ffn")
def pack(src: Bytes, dst: Packed, blocks: Int) abi("C"):
    # Four 40-byte groups per block, each with an 8-byte header and
    # 32 bytes containing two sets of four-bit values.
    for i in range(blocks):
        var block = src.unsafe_offset(144 * i)
        var scales = block.unsafe_offset(4)
        comptime for pair in range(4):
            var p = dst.unsafe_offset(160 * i + 40 * pair)
            p.unsafe_store(0, block.unsafe_load[width=4](0))
            comptime for k in range(2):
                comptime g = 2 * pair + k
                comptime if g < 4:
                    p.unsafe_store(4 + k, scales.unsafe_load(g) & 63)
                    p.unsafe_store(6 + k, scales.unsafe_load(g + 4) & 63)
                else:
                    var low = scales.unsafe_load(g + 4)
                    p.unsafe_store(4 + k, (low & 15) | ((scales.unsafe_load(g - 4) >> 6) << 4))
                    p.unsafe_store(6 + k, (low >> 4) | ((scales.unsafe_load(g) >> 6) << 4))
            comptime for j in range(2):
                p.unsafe_store(8 + j * 16, block.unsafe_load[width=16](16 + pair * 32 + j * 16))
