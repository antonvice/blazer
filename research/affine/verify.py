"""Check the first logit vector of each live chat, and all rows of the projection probes."""
import json
from pathlib import Path
import sys

import mlx.core as mx
import numpy as np
from mlx_lm import load, stream_generate

d = Path(".cache/affine")
a = Path("research/affine")
bits = int(sys.argv[1])


def compare(ref, actual):
    assert ref.shape == actual.shape and np.isfinite(actual).all() and np.isfinite(ref).all()
    u, v = ref.astype(np.float64), actual.astype(np.float64)
    return dict(n=u.size, cosine=float((u*v).sum() / np.sqrt((u*u).sum()*(v*v).sum())),
                relative_l2=float(np.linalg.norm(v-u)/np.linalg.norm(u)),
                identical=int(np.sum(u == v)), max_abs=float(abs(u-v).max()))


for role in ("gate", "down", "head"):
    ref, ours = (np.fromfile(d/f"{engine}{bits}{role}", np.float32) for engine in ("mlx", "mojo"))
    assert ref.size == dict(gate=294912, down=81920, head=248320)[role]
    result = compare(ref, ours)
    assert result["relative_l2"] < 0.002
    print(json.dumps(dict(bits=bits, role=role, **result)))

model, tokenizer = load(f".cache/bench001/mlx{bits}")
rows = [json.loads(r) for r in (a/"chats.jsonl").read_text().splitlines()]
jobs = [json.loads(r) for r in (d/"inputs").read_text().splitlines()]
ours = np.fromfile(d/f"logits{bits}", np.float32).reshape(len(jobs), 248320)
for row, values in zip(jobs, ours):
    index = row["index"]
    first = {x["arm"]: x["tokens"][0] for x in rows if x["index"] == index}
    saved = []

    def keep(_, logits):
        saved.append(logits)
        return logits

    ids = tokenizer.encode(row["prompt"], add_special_tokens=False)
    next(stream_generate(model, tokenizer, ids, max_tokens=1, logits_processors=[keep]))
    ref = np.array(saved[0].astype(mx.float32)).ravel()
    assert first[f"mlx{bits}"] == ref.argmax() and first[f"mojo{bits}"] == values.argmax()
    print(json.dumps(dict(index=index, bits=bits, role="logits",
                          same=bool(ref.argmax() == values.argmax()), **compare(ref, values))))
