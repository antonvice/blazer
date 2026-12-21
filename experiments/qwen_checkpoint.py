"""Compare a pinned Qwen hybrid checkpoint with pristine llama.cpp on the same Mac."""

import argparse
import fcntl
import json
from pathlib import Path
from statistics import median

from mac_matrix import DEVICES, WORK, corpus, probe_pair
from research import CACHE, REFERENCE, ROOT, binary_id, save, sha
from workload import machine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "filename", help="exact filename of a pinned, locally present GGUF"
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="use a separate directory for a fresh measurement series",
    )
    parser.add_argument("--device", choices=DEVICES, help="measure a single device")
    parser.add_argument(
        "--context", type=int, help="measure one context including 32 output tokens"
    )
    args = parser.parse_args()
    if args.context is not None and args.context < 64:
        parser.error("the probe requires at least 32 input and 32 output tokens")
    repos = json.loads((ROOT / "engine/models.json").read_text())["repositories"]
    pins = [
        r
        for r in repos
        if args.filename in r["files"]
        and r["base"].startswith("Qwen/")
        and "mmproj" not in args.filename
    ]
    if len(pins) != 1:
        parser.error("choose a unique pinned Qwen text GGUF from engine/models.json")
    pin = pins[0]
    model = CACHE / "models" / args.filename
    digest = sha(model)
    if digest != pin["files"][args.filename]:
        raise ValueError("weight digest differs from the pin")
    dest = args.output or ROOT / "results/checkpoints" / model.stem
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / ".sweep.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        sweep(args, model, pin, digest, dest)


def sweep(args, model, pin, digest, dest):
    build = CACHE / "build/bin"
    WORK.mkdir(parents=True, exist_ok=True)
    source = corpus()
    host = machine()
    if not host:
        raise RuntimeError("Mac hardware identification required")
    meta = {
        "model": args.filename,
        "repository": pin["repo"],
        "revision": pin["revision"],
        "sha256": digest,
        "bytes": model.stat().st_size,
        "machine": host,
        "corpus": sha(source),
        "probe": sha(CACHE / "obj/release-probe"),
        "build": binary_id(build),
        "reference": binary_id(REFERENCE),
    }
    env = dest / "environment.json"
    if env.exists() and json.loads(env.read_text()) != meta:
        raise RuntimeError("stored measurements have a different environment")
    save(env, meta)
    choices = []
    for n in (args.context,) if args.context is not None else (128, 1024, 4096):
        for device in (args.device,) if args.device else DEVICES:
            runs = []
            for i in range(4 if n == 1024 else 1):
                path = dest / f"{device}-{n}-{i + 1}.json"
                pair = json.loads(path.read_text()) if path.exists() else None
                if pair is None or any(
                    "error" in t or t["suspended_s"] > 1 for t in pair["runs"].values()
                ):
                    pair = probe_pair(
                        model,
                        model.stem.removeprefix(pin["base"].split("/")[-1] + "-"),
                        device,
                        n,
                        source,
                        build,
                        reference_first=bool(i % 2),
                    )
                    save(path, pair)
                if not pair["exact"] or any(
                    t["suspended_s"] > 1 for t in pair["runs"].values()
                ):
                    raise RuntimeError(
                        f"failed parity or interrupted measurement: {path}"
                    )
                project = pair["runs"]["project"]
                runs.append(project)
                print(
                    device,
                    n,
                    i + 1,
                    round(project["ttft_s"], 2),
                    round(project["decode_tps"], 1),
                    flush=True,
                )
            choices.append(
                {
                    "sha256": digest,
                    "device": device,
                    "shape": [n, n - 32, 32],
                    "ttft_s": median(t["ttft_s"] for t in runs),
                    "decode_tps": median(t["decode_tps"] for t in runs),
                    "seconds": median(t["ttft_s"] + 31 / t["decode_tps"] for t in runs),
                    "observations": len(runs),
                    "ttft_range_s": [
                        min(t["ttft_s"] for t in runs),
                        max(t["ttft_s"] for t in runs),
                    ],
                }
            )
    dispatch = dest / "dispatch.json"
    if dispatch.exists():
        measured = {(r["device"], tuple(r["shape"])) for r in choices}
        choices.extend(
            r
            for r in json.loads(dispatch.read_text())["workloads"]
            if (r["device"], tuple(r["shape"])) not in measured
        )
    save(
        dispatch,
        {
            "machine": host,
            "threads": 4,
            "binaries": meta["build"],
            "workloads": choices,
        },
    )


if __name__ == "__main__":
    main()
