"""Replay the six archived Blazer route streams with different expert budgets."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "research/qwen4-long")
from screen import Cache, sim


def replay(trace, requests, mib):
    _, k, groups, records = trace
    layers = {}
    for g in groups:
        slots = sim["n_slots_of"](g, mib, 0, k)
        assert slots >= g.n_expert
        cache = Cache(g.layers, g.n_expert, slots)
        cache.gain = 1
        for layer in g.layers:
            layers[layer] = cache, g.expert_bytes
    stream = iter(records)
    for row in requests:
        stats = row["stats"]
        left = stats["selections"]
        single = batch = calls = resident = misses = 0
        while left > 0:
            layer, width, ids = next(stream)
            left -= len(ids)
            cache, size = layers[layer]
            n = len(ids) // width
            cache.hist = Counter(ids) if n >= 32 else None
            cache.floor = n if cache.hist else 0
            count, _ = cache.plan(layer, ids, width, 0, lambda _: 0)
            if n == 1:
                calls += 1
                resident += count == 0
                misses += count
                single += count * size
            else:
                batch += count * size
        assert left == 0
        if mib == row["cacheMiB"]:
            assert batch == stats["batch_bytes"] and single + batch == stats["uploaded"]
            assert misses == stats["misses"] - stats["batch_misses"]
        if row["label"] != "Warmup":
            yield row["label"], calls, resident, misses, single, batch
    assert next(stream, None) is None


if __name__ == "__main__":
    archive = Path(__file__).with_name("requests.jsonl")
    expected = {r["block"]: r["trace"] for r in map(json.loads, archive.read_text().splitlines())
                if r["engine"] == "current"}
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["block", "cache_mib", "chat", "single_calls", "all_hits", "single_misses",
                  "single_bytes", "batch_bytes"])
    for block in range(6):
        folder = Path(Path(f".cache/q4sched/{block}-current.log").read_text().splitlines()[0])
        path = folder / "current.trace"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected[block]
        rows = list(map(json.loads, (folder / "runs.jsonl").read_text().splitlines()))
        for mib in (2721, 4096, 6144, 8192):
            for result in replay(sim["read_trace"](path), rows, mib):
                out.writerow([block, mib, *result])
