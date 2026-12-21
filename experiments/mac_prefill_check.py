"""Check that the prefill trial reached the target and confirm any proposed speed promotion."""

import json
import os
import subprocess
import tempfile
from pathlib import Path

from efficiency import sample
from mac_matrix import OUT, WORK, corpus
from research import CACHE, RESULTS, binary_id, save, scored


def main():
    name = "q4-prefill-panel"
    trial = RESULTS / name
    meta = json.loads((trial / "manifest.json").read_text())
    decision = json.loads((trial / "result.json").read_text())["decision"]
    inc = meta["incumbent"]
    candidate = meta["candidate"]
    target = Path(candidate["binary"])
    if binary_id(target) != candidate["binaries"]:
        raise ValueError("trial digest mismatch")
    # The short smoke prompt in the fixed evaluator is smaller than the tiling threshold.
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        env = dict(
            os.environ,
            DYLD_LIBRARY_PATH=str(target),
            LAB_TRACE="1",
            LAB_VARIANT="mojo",
            LAB_PACKED_Q4="0",
            LAB_REPACK_CACHE=str(CACHE / "packed-weights"),
        )
        p = subprocess.run(
            [
                CACHE / "obj/release-probe",
                CACHE / "models/Qwen3.5-0.8B-Q4_K_M.gguf",
                "cpu",
                "1024",
                "32",
                corpus(),
                Path(tmp) / "out.json",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            check=True,
        )
        trace = "lab CPU kernel: q4_prefill_panel" in p.stderr
        row = json.loads((Path(tmp) / "out.json").read_text())
        reference = json.loads((OUT / "matrix/Q4_K_M-cpu-1024.json").read_text())[
            "runs"
        ]["reference"]
        exact = all(
            row[k] == reference[k]
            for k in ("input_sha256", "ids", "prompt_snapshot", "final_snapshot")
        )
    report = {
        "fixed_workload": decision,
        "observed_prefill_panel": trace,
        "late_parity_1k": exact,
    }
    pairs = []
    if decision == "speed" and trace and exact:
        for i in range(6):
            rows = {}
            for entry in (inc, candidate) if i % 2 == 0 else (candidate, inc):
                rows[entry["name"]] = sample(
                    "mojo",
                    "cpu",
                    "Q4_K_M",
                    [4096],
                    32,
                    CACHE / "packed-weights",
                    Path(entry["binary"]),
                )
            a, b = rows[inc["name"]], rows[candidate["name"]]
            if a["runs"][0]["token_hash"] != b["runs"][0]["token_hash"]:
                raise ValueError("4K token mismatch")
            pairs.append([a, b])
            save(trial / "release-holdout.json", pairs)
        report["holdout"] = scored(pairs)
    report["accept"] = bool(pairs) and report["holdout"]["decision"] == "speed"
    save(OUT / "prefill-decision.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
