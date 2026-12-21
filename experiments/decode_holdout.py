"""Compare the two frozen CPU candidates with pristine llama.cpp at unseen token counts."""

import fcntl
import json
from itertools import permutations
from pathlib import Path
from statistics import median

from efficiency import sample
from research import CACHE, REFERENCE, RESULTS, WORK, binary_id, save


def main():
    names = ("llama.cpp", "mapped-repack", "q6-head")
    builds = {"llama.cpp": REFERENCE}
    for name in names[1:]:
        record = json.loads((RESULTS / name / "manifest.json").read_text())["candidate"]
        directory = Path(record["binary"])
        if binary_id(directory) != record["binaries"]:
            raise ValueError(f"{name} changed since its research run")
        builds[name] = directory
    rounds = []
    dst = RESULTS / "q6-head"
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for i, order in enumerate(permutations(names)):
            rows = {}
            prompts = (64, 512) if i % 2 == 0 else (512, 64)
            for name in order:
                stock = name == "llama.cpp"
                rows[name] = sample(
                    "stock" if stock else "mojo",
                    "cpu",
                    "Q4_K_M",
                    prompts,
                    128,
                    None if stock else CACHE / "packed-weights",
                    builds[name],
                )
            signatures = {
                (r["input_hash"], *(s["token_hash"] for s in r["runs"]))
                for r in rows.values()
            }
            if len(signatures) != 1:
                raise ValueError(f"output mismatch in round {i + 1}")
            rounds.append(rows)
            save(dst / "holdout.json", rounds)
            print(f"Holdout {i + 1}/6", flush=True)
    summary = {}
    for name in names:
        rows = [r[name] for r in rounds]
        summary[name] = {
            "seconds": median(sum(t["seconds"] for t in r["runs"]) for r in rows),
            "peak_mib": median(r["peak_physical"] for r in rows) / 2**20,
            "resident_mib": median(r["rss"] for r in rows) / 2**20,
            "ready_s": median(r["ready_s"] for r in rows),
            "by_prompt": {
                n: {
                    k: median(t[k] for r in rows for t in r["runs"] if t["prompt"] == n)
                    for k in ("pp", "tg", "seconds")
                }
                for n in (64, 512)
            },
        }
    for name in names[:-1]:
        changes = [
            100
            * (
                sum(t["seconds"] for t in r["q6-head"]["runs"])
                / sum(t["seconds"] for t in r[name]["runs"])
                - 1
            )
            for r in rounds
        ]
        summary[name]["head_paired_latency_pct"] = changes
        summary[name]["head_latency_wins"] = sum(c < 0 for c in changes)
    save(dst / "holdout-summary.json", summary)


if __name__ == "__main__":
    main()
