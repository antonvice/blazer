"""Return the byte offset of an ordered target batch in the draft state buffer."""
comptime Indices = Pointer[Int32, ImmUntrackedOrigin]


@export("lab_handoff_offset")
def handoff_offset(
    ids: Indices, rows: Int32, limit: Int32, stride: Int64
) abi("C") -> Int64:
    # Beyond limit the buffer holds carry rows. Never write those from a batch.
    if rows < 1 or rows > limit or stride <= 0:
        return -1
    var first = ids.unsafe_load(0)
    if first < 0 or first > limit - rows:
        return -1
    for i in range(1, Int(rows)):
        if ids.unsafe_load(i) != first + Int32(i):
            return -1
    return Int64(first) * stride
