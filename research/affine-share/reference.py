"""Independent causal attention in float64, including gating, for eight query rows."""
from pathlib import Path
import json
import numpy as np
import sys

root = Path(".cache/affine-share")
rows = np.array([0, 1, 7, 31, 32, 63, 96, 127])
history = np.memmap(root / "kv.bin", np.uint16, "r", shape=(65536,2,4,256))


def decode(x):
    return (x.astype(np.uint32) << 16).view(np.float32).astype(np.float64)


def reference(n):
    q, g = decode(np.fromfile(root / f"q{n}.bin",np.uint16).reshape(2,128,16,256)[:,rows])
    result = np.empty_like(q)
    mask = np.arange(n) > n-128+rows[:,None,None]
    for h in range(4):
        cols = slice(4*h,4*h+4)
        k = decode(history[:n,0,h])
        scores = (q[:,cols].reshape(-1,256) @ k.T).reshape(len(rows),4,n)/16
        scores = np.where(mask, -np.inf, scores)
        p = np.exp(scores-scores.max(axis=-1,keepdims=True))
        p /= p.sum(axis=-1,keepdims=True)
        v = decode(history[:n,1,h])
        result[:,cols] = (p.reshape(-1,n) @ v).reshape(len(rows),4,256)
    return result/(1+np.exp(-g))


for n in (8192,16384,32768,49152,65536):
    y = reference(n)
    errors = {}
    for op in ["mlx","nativeStrip",*sys.argv[1:]]:
        got = np.fromfile(root / f"{op}{n}.bin",np.float32).reshape(128,16,256)[rows]
        rel = np.linalg.norm(got-y)/np.linalg.norm(y)
        assert np.isfinite(rel)
        errors[op] = float(rel)
    print(json.dumps(dict(kv=n, rows=rows.tolist(), relative_l2=errors)),flush=True)
