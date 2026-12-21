"""Compare fresh Qwen3.5-4B streaming requests with controlled prefill scheduling."""

import argparse
import contextlib
import hashlib
import json
import os
import re
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from context import command, request, session
from launch import UnixHTTP
from mac_matrix import WORK, corpus
from prefix_study import ORDERS
from research import CACHE, REFERENCE, ROOT, binary_id, save, sha
from workload import machine

DEST = ROOT / "results/fresh-prefill"
MODEL = CACHE / "models/Qwen3.5-4B-Q4_K_M.gguf"
PROJECT = CACHE / "build/bin"
BASE = "checkpoints-512"
MODES = (BASE, "fresh-128", "fresh-256", "fresh-512", "fresh-1024")
OUTPUT = 32


def stream(path, ids):
    payload = json.dumps(
        {
            "prompt": ids,
            "n_predict": OUTPUT,
            "ignore_eos": True,
            "temperature": 0,
            "return_tokens": True,
            "cache_prompt": False,
            "stream": True,
        }
    )
    conn = UnixHTTP(str(path), timeout=600)
    tokens, first, timings = [], None, None
    try:
        start = time.perf_counter()
        conn.request(
            "POST", "/completion", payload, {"Content-Type": "application/json"}
        )
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(reply.read(1000))
        for line in reply:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            event = json.loads(line[6:])
            if event.get("tokens") and first is None:
                first = time.perf_counter() - start
            tokens.extend(event.get("tokens", []))
            if event.get("stop"):
                timings = event["timings"]
        total = time.perf_counter() - start
    finally:
        conn.close()
    if (
        first is None
        or not timings
        or len(tokens) != OUTPUT
        or timings["predicted_n"] != OUTPUT
        or timings["prompt_n"] != len(ids)
        or timings["cache_n"] != 0
    ):
        raise ValueError(
            f"Incomplete or cached stream: {timings}, {len(tokens)} output IDs"
        )
    return {"ttft_s": first, "total_s": total, "ids": tokens, "timings": timings}


def run(build, mode, excerpt, n, case, *, trace_dir=None):
    folder = {
        "project": PROJECT,
        "reference": REFERENCE,
        "eight-group": CACHE / "gdn-groups/bin",
    }[build]
    batch = int(mode.split("-")[1])
    config = {
        "model": str(MODEL),
        "device": "MTL0",
        "threads": 4,
        "context": n + OUTPUT,
        "mtp_active": False,
        "projector": None,
        "flash_attention": "on",
        "prompt_batch_size": batch,
    }
    if mode != BASE:
        config["context_checkpoints"] = 0
    cmd = command(config)
    cmd[0] = str(folder / "llama-server")
    if trace_dir:
        cmd += ["--verbosity", "5", "--slot-save-path", str(trace_dir)]
    env = dict(
        os.environ,
        DYLD_LIBRARY_PATH=str(folder),
        LAB_VARIANT="stock" if build == "reference" else "mojo",
        LAB_PACKED_Q4="0",
    )
    if trace_dir and build == "eight-group":
        env["GGML_METAL_FUSION_DEBUG"] = "2"
    with session(cmd, env) as path:

        def encode(s):
            return request(path, "/tokenize", {"content": s, "add_special": False})[
                "tokens"
            ]

        head = encode("Project archive.\n")
        tail = encode(
            f"\nThe parcel code is CEDAR-{417 + case}.\nWhat is the parcel code?\nAnswer:"
        )
        ids = head + encode(excerpt)[: n - len(head) - len(tail)] + tail
        if len(ids) != n:
            raise ValueError("insufficient corpus")
        request(
            path,
            "/completion",
            {
                "prompt": "Unrelated warmup.",
                "n_predict": 4,
                "temperature": 0,
                "ignore_eos": True,
                "cache_prompt": False,
            },
        )
        log = path.parent / "server.log"
        offset = log.stat().st_size
        start = time.time()
        awake = time.clock_gettime(time.CLOCK_UPTIME_RAW)
        row = stream(path, ids)
        if (
            time.time() - start - (time.clock_gettime(time.CLOCK_UPTIME_RAW) - awake)
            > 1
        ):
            raise RuntimeError("system suspended during timing")
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.connect(str(path))
            pid = peer.getsockopt(0, 2)
        physical, peak, rss = map(
            int,
            subprocess.check_output(
                [CACHE / "obj/footprint", str(pid)], text=True
            ).split(),
        )
        with log.open("rb") as f:
            f.seek(offset)
            log_text = f.read().decode(errors="replace")
        row.update(
            build=build,
            mode=mode,
            input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            physical_bytes=physical,
            peak_physical_bytes=peak,
            rss_bytes=rss,
            command=cmd,
        )
        if trace_dir:
            filename = "slot.bin"
            request(path, "/slots/0?action=save", {"filename": filename})
            slot = Path(trace_dir) / filename
            if slot.stat().st_size < 1024:
                raise ValueError("incomplete slot")
            row["slot_sha256"] = sha(slot)
            row["slot_bytes"] = slot.stat().st_size
            row["eight_group_dispatches"] = log_text.count(
                "eight SIMD groups per threadgroup"
            )
            row["checkpoints_mib"] = [
                float(x)
                for x in re.findall(
                    r"created context checkpoint[^\n]*size = ([.\d]+) MiB", log_text
                )
            ]
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage",
        choices=("screen", "confirm", "holdout", "trace", "kernel", "kernel-holdout"),
    )
    p.add_argument("--candidate", choices=MODES[1:])
    p.add_argument("--output", type=Path, default=DEST)
    a = p.parse_args()
    if a.stage in ("confirm", "holdout", "trace") and not a.candidate:
        p.error("confirmation and holdout require a candidate")
    a.output.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    src = corpus()
    pin = json.loads((ROOT / "engine/models.json").read_text())["repositories"]
    md = sha(MODEL)
    if not any(r["files"].get(MODEL.name) == md for r in pin):
        raise ValueError("weight hash does not match manifest")
    meta = {
        "machine": machine(),
        "model": md,
        "corpus": sha(src),
        "project": binary_id(PROJECT),
        "reference": binary_id(REFERENCE),
    }
    if not meta["machine"]:
        raise ValueError("Mac identification unavailable")
    manifest = a.output / "environment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("study environment changed")
    save(manifest, meta)
    doc = src.read_text()
    if a.stage == "screen":
        cases = [
            (
                992,
                0,
                [
                    ("project", m)
                    for m in (BASE, "fresh-256", "fresh-1024", "fresh-128", "fresh-512")
                ],
            )
        ]
    elif a.stage == "trace":
        cases = [
            (
                992,
                0,
                [
                    ("project", BASE),
                    ("reference", BASE),
                    ("eight-group", BASE),
                    ("project", "fresh-512"),
                    ("project", a.candidate),
                    ("reference", a.candidate),
                ],
            )
        ]
    elif a.stage in ("kernel", "kernel-holdout"):
        # Six distinct excerpts balance every order of the three engines.
        import itertools

        orders = itertools.permutations(("project", "eight-group", "reference"))
        cases = [
            (992, i, [(b, BASE) for b in order])
            for i, order in enumerate(orders, start=7)
        ]
        if a.stage == "kernel-holdout":
            order = [("eight-group", BASE), ("project", BASE), ("reference", BASE)]
            cases = [(4064, 13, order), (4064, 14, order[::-1])]
            remaining = [
                p
                for p in itertools.permutations(order)
                if list(p) not in (order, order[::-1])
            ]
            cases.extend((4064, i, list(p)) for i, p in enumerate(remaining, start=15))
        lib = CACHE / "gdn-groups/bin/libggml-metal.dylib"
        kernel_manifest = a.output / "kernel-environment.json"
        hashes = {
            "metal_sha256": sha(lib),
            "patch_sha256": sha(ROOT / "experiments/gdn-groups.patch"),
        }
        if (
            kernel_manifest.exists()
            and json.loads(kernel_manifest.read_text()) != hashes
        ):
            raise ValueError("experimental library changed")
        oracle = json.loads((a.output / "gdn-groups-correctness.json").read_text())
        tested = {(r["model"], r["input"]) for r in oracle["cases"] if r["exact"]}
        if (
            hashes["metal_sha256"] != oracle["candidate_metal_sha256"]
            or hashes["patch_sha256"] != oracle["patch_sha256"]
            or (MODEL.name, 4064) not in tested
        ):
            raise ValueError(
                "run check_gdn_prefill.py with this library before timing it"
            )
        save(kernel_manifest, hashes)
    else:
        arms = [(b, m) for b in ("project", "reference") for m in (BASE, a.candidate)]
        specs = (
            [(992, i) for i in range(1, 5)]
            if a.stage == "confirm"
            else [(4064, 5), (4064, 6)]
        )
        cases = [(n, i, [arms[j] for j in ORDERS[(i - 1) % 4]]) for n, i in specs]
    for n, case, order in cases:
        key = a.stage + ("-" + a.candidate if a.candidate else "")
        out = a.output / f"{key}-{n}-{case}.json"
        rows = json.loads(out.read_text()) if out.exists() else []
        if [(r["build"], r["mode"]) for r in rows] != order[: len(rows)]:
            raise ValueError("saved order changed")
        for build, mode in order[len(rows) :]:
            offset = case * 12000
            with (
                tempfile.TemporaryDirectory(dir=WORK)
                if a.stage == "trace"
                else contextlib.nullcontext()
            ) as tmp:
                row = run(
                    build,
                    mode,
                    doc[offset : offset + max(16000, n * 8)],
                    n,
                    case,
                    trace_dir=tmp,
                )
            if rows and row["input_sha256"] != rows[0]["input_sha256"]:
                raise ValueError("tokenized inputs differ")
            rows.append(row)
            save(out, rows)
            print(
                out.stem,
                build,
                mode,
                round(row["ttft_s"], 2),
                round(row["total_s"], 2),
                flush=True,
            )


if __name__ == "__main__":
    main()
