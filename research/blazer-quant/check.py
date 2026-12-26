"""Exercise the native codecs on generated floats. No model weights required."""
import math
import struct
import subprocess
import tempfile
from pathlib import Path


def write(path, tensors, kind=0, shard=None):
    data = bytearray()
    meta = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0 if shard is None else 2))
    if shard is not None:
        for key, value in [(b"split.count", 2), (b"split.no", shard)]:
            meta.extend(struct.pack("<Q", len(key)) + key + struct.pack("<IH", 2, value))
    for name, dims, values in tensors:
        meta.extend(struct.pack("<Q", len(name)) + name.encode())
        meta.extend(struct.pack(f"<I{len(dims)}QIQ", len(dims), *dims, kind, len(data)))
        if kind == 12:  # Q4_K metadata fixture, 144 bytes for 256 weights
            data.extend(bytes(math.prod(dims)//256*144))
        else:
            data.extend(struct.pack(f"<{math.prod(dims)}f", *values))
        data.extend(bytes(-len(data) % 32))
    path.write_bytes(meta + bytes(-len(meta) % 32) + data)


with tempfile.TemporaryDirectory() as tmp:
    source, imatrix, scores = (Path(tmp)/s for s in ["sample.gguf", "stats.gguf", "scores.txt"])
    weights, stats = [], []
    for name, n in [("blk.0.attn_q.weight", 1), ("blk.1.ffn_up_exps.weight", 2)]:
        values = [math.sin(i*.31) + (i % 29 == 0)*4 for i in range(256*32*n)]
        weights.append((name, [256,32,n], values))
        stats.extend([(name+".in_sum2", [256,n], [1. + i % 7 for i in range(256*n)]),
                      (name+".counts", [n], [8.,1.][:n])])
    write(source, weights)
    write(imatrix, stats)
    cmd = [".cache/quant/score", source, imatrix]
    raw = subprocess.check_output(cmd, text=True)
    print(raw, end="")
    assert len(raw.splitlines()) == 9
    parts = [Path(tmp)/f"part{i}.gguf" for i in range(2)]
    for i, part in enumerate(parts):
        write(part, [weights[i]], shard=i)
    assert subprocess.check_output([cmd[0], *parts, imatrix], text=True) == raw
    for invalid in [parts[:1], parts[::-1], [parts[0], parts[0]]]:
        failed = subprocess.run([cmd[0], *invalid, imatrix], text=True, capture_output=True)
        assert failed.returncode and "shard" in failed.stderr and "# complete" not in failed.stdout
    iq = subprocess.check_output([cmd[0], *parts, imatrix, "--iq"], text=True)
    assert len(iq.splitlines()) == 19
    scores.write_text(iq)
    low = subprocess.check_output(["node", "research/blazer-quant/recipe.mjs", scores, "6336"], text=True)
    assert low.count("=iq2_xxs") == 2
    parts[1].write_bytes(parts[1].read_bytes()[:-1])
    for error in ("Truncated", "Duplicate"):
        failed = subprocess.run([cmd[0], "--inventory", *parts], text=True, capture_output=True)
        assert failed.returncode and error in failed.stderr
        write(parts[1], [weights[0]], shard=1)
    scores.write_text(raw)
    result = subprocess.check_output(["node", "research/blazer-quant/recipe.mjs", scores, "13824"], text=True)
    assert len(result.splitlines()) == 2 and result.count("=q4_K") == 2
    target, rules = Path(tmp)/"export.gguf", Path(tmp)/"types.txt"
    rules.write_text(result)
    write(target, weights, kind=12)
    size = target.stat().st_size
    audit = [cmd[0], "--audit", rules]
    checked = subprocess.check_output([*audit, str(size), target], text=True)
    assert "2 matched rules, 13824 selected matrix bytes" in checked
    print(checked, end="")
    for cap, path, error in [(size-1, target, "exceeds"), (source.stat().st_size, source, "Unmatched"),
                             (size, target, "Truncated")]:
        if error == "Truncated":
            target.write_bytes(target.read_bytes()[:-1])
        failed = subprocess.run([*audit, str(cap), path], text=True, capture_output=True)
        assert failed.returncode and error in failed.stderr, failed.stderr
    print(result, end="")
    stats[-1][2][1] = 0.
    write(imatrix, stats)
    broken = subprocess.run(cmd, text=True, capture_output=True)
    assert broken.returncode and "Uncalibrated" in broken.stderr and "# complete" not in broken.stdout
