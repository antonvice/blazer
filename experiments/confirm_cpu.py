"""Repeat the original fixed workload with the accepted CPU build and pristine reference."""

import fcntl
import json
from pathlib import Path

from efficiency import sample
from research import (
    CACHE,
    OUTPUT,
    PAIRS,
    PROMPTS,
    REFERENCE,
    RESULTS,
    WORK,
    binary_id,
    save,
    scored,
)


def main():
    with (WORK / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        record = json.loads((RESULTS / "mapped-repack/manifest.json").read_text())
        candidate = record["candidate"]
        binary = Path(candidate["binary"])
        if binary_id(binary) != candidate["binaries"]:
            raise ValueError("accepted build changed")
        if (
            tuple(record["input_lengths"]),
            record["output_length"],
            record["pairs"],
        ) != (PROMPTS, OUTPUT, PAIRS):
            raise ValueError("confirmation workload differs from the original trial")
        pairs = []
        dst = RESULTS / "mapped-repack"
        for i in range(PAIRS):
            rows = {}
            for stock in (True, False) if i % 2 == 0 else (False, True):
                rows[stock] = sample(
                    "stock" if stock else "mojo",
                    "cpu",
                    "Q4_K_M",
                    PROMPTS if i % 2 == 0 else PROMPTS[::-1],
                    OUTPUT,
                    None if stock else CACHE / "packed-weights",
                    REFERENCE if stock else binary,
                )
            a, b = rows[True], rows[False]
            if (a["input_hash"], *(r["token_hash"] for r in a["runs"])) != (
                b["input_hash"],
                *(r["token_hash"] for r in b["runs"]),
            ):
                raise ValueError("confirmation token mismatch")
            pairs.append((a, b))
            save(dst / "confirmation.json", pairs)
            print(f"Confirmation {i + 1}/{PAIRS}", flush=True)
        save(dst / "confirmation-summary.json", scored(pairs))


if __name__ == "__main__":
    main()
