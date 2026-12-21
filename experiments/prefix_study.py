"""Counterbalanced fresh-server study of an appended turn on the pinned M4 backend."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from context import command, request, session
from mac_matrix import WORK, corpus
from research import CACHE, REFERENCE, ROOT, binary_id, save, sha
from workload import machine

DEFAULT = ROOT / "results/prefix-study"
PROJECT = CACHE / "build/bin"
ARMS = ("project-off", "project-on", "reference-off", "reference-on")
# Each build/setting occupies every position and precedes every other once.
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
OUTPUT = 24


def run_arm(model, device, arm, excerpt, initial_tokens, case, capture=None):
    reference = arm.startswith("reference")
    enabled = arm.endswith("-on")
    folder = REFERENCE if reference else PROJECT
    config = {
        "model": str(model),
        "device": device,
        "threads": 4,
        "context": initial_tokens + 128,
        "mtp_active": False,
        "projector": None,
        "flash_attention": "on",
    }
    cmd = command(dict(config, cache_prompt=enabled))
    cmd[0] = str(folder / "llama-server")
    if capture:
        cmd += ["--slot-save-path", str(capture)]
    env = dict(
        os.environ,
        DYLD_LIBRARY_PATH=str(folder),
        LAB_VARIANT="stock" if reference else "mojo",
        LAB_PACKED_Q4="0",
    )
    env.pop("LAB_REPACK_CACHE", None)
    if device == "cpu" and not reference:
        env["LAB_REPACK_CACHE"] = str(CACHE / "packed-weights")
    with session(cmd, env) as path:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.connect(str(path))
            pid = peer.getsockopt(0, 2)

        def ids(s):
            return request(path, "/tokenize", {"content": s, "add_special": False})[
                "tokens"
            ]

        def generate(tokens):
            start = time.perf_counter()
            row = request(
                path,
                "/completion",
                dict(
                    prompt=tokens,
                    temperature=0,
                    n_predict=OUTPUT,
                    ignore_eos=True,
                    return_tokens=True,
                    **({"n_probs": 8} if capture else {}),
                ),
            )
            elapsed = time.perf_counter() - start
            t = row["timings"]
            if (
                t["prompt_n"] + t["cache_n"] != len(tokens)
                or len(row["tokens"]) != OUTPUT
                or t["predicted_n"] != OUTPUT
            ):
                raise RuntimeError(f"wrong token counts: {t}")
            result = {
                "seconds": elapsed,
                "prompt_s": t["prompt_ms"] / 1000,
                "decode_s": t["predicted_ms"] / 1000,
                "evaluated": t["prompt_n"],
                "reused": t["cache_n"],
                "output_ids": row["tokens"],
            }
            if capture:
                probs = row["completion_probabilities"]
                if len(probs) != OUTPUT or any(
                    len(t["top_logprobs"]) != 8 for t in probs
                ):
                    raise RuntimeError("incomplete pre-sampling top-eight distribution")
                filename = f"{len(tokens)}.bin"
                request(path, "/slots/0?action=save", {"filename": filename})
                file = capture / filename
                if file.stat().st_size < 1024:
                    raise RuntimeError("incomplete slot snapshot")
                result["slot_bytes"] = file.stat().st_size
                result["slot_sha256"] = sha(file)
                result["top8_sha256"] = hashlib.sha256(
                    json.dumps(probs, sort_keys=True).encode()
                ).hexdigest()
            return result

        request(
            path,
            "/completion",
            {
                "prompt": "Unrelated warmup.",
                "n_predict": 4,
                "temperature": 0,
                "cache_prompt": False,
            },
        )
        code = f"CEDAR-{417 + case}"
        head = ids("Archive excerpt.\n")
        tail = ids(
            f"\nThe parcel code is {code}.\nQuestion: What is the parcel code?\nAnswer:"
        )
        doc = ids(excerpt)[: initial_tokens - len(head) - len(tail)]
        first_input = head + doc + tail
        if len(first_input) != initial_tokens:
            raise RuntimeError("insufficient corpus")
        first = generate(first_input)
        second_input = (
            first_input
            + first["output_ids"]
            + ids(
                "\nQuestion: Repeat the parcel code exactly, including the hyphen.\nAnswer:"
            )
        )
        second = generate(second_input)
        hashes = [
            hashlib.sha256(json.dumps(x).encode()).hexdigest()
            for x in (first_input, second_input)
        ]
        current, peak, rss = map(
            int,
            subprocess.check_output(
                [CACHE / "obj/footprint", str(pid)], text=True
            ).split(),
        )
    return {
        "first": first,
        "followup": second,
        "input_sha256": hashes,
        "physical_bytes": current,
        "peak_physical_bytes": peak,
        "rss_bytes": rss,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT)
    p.add_argument(
        "--verify-state-only",
        action="store_true",
        help="capture server slot and top-eight distribution digests in a separate untimed test",
    )
    args = p.parse_args()
    WORK.mkdir(exist_ok=True, parents=True)
    src = corpus()
    data = src.read_text()
    pins = json.loads((ROOT / "engine/models.json").read_text())["repositories"]
    models = {}
    for size in ("0.8B", "4B"):
        f = f"Qwen3.5-{size}-Q4_K_M.gguf"
        model = CACHE / "models" / f
        if not any(r["files"].get(f) == sha(model) for r in pins if f in r["files"]):
            raise RuntimeError(f"unverified {f}")
        models[size] = model
    dest = args.output
    dest.mkdir(exist_ok=True, parents=True)
    env = {
        "machine": machine(),
        "project": binary_id(PROJECT),
        "reference": binary_id(REFERENCE),
        "corpus_sha256": sha(src),
        "model_sha256": {s: sha(m) for s, m in models.items()},
        "output": OUTPUT,
        "threads": 4,
    }
    if not env["machine"]:
        raise RuntimeError("M4 study requires Mac hardware identification")
    env_file = dest / "environment.json"
    if env_file.exists() and json.loads(env_file.read_text()) != env:
        raise RuntimeError("environment differs; use a fresh --output")
    save(env_file, env)
    if args.verify_state_only:
        checks = {}
        for arm in ARMS:
            with tempfile.TemporaryDirectory() as tmp:
                checks[arm] = run_arm(
                    models["4B"], "MTL0", arm, data[:50000], 512, 0, Path(tmp)
                )
        save(dest / "state-check.json", checks)
        return
    specs = [("4B", "MTL0", 512, i) for i in range(8)]
    specs.extend(
        [
            ("4B", "MTL0", 128, 0),
            ("4B", "MTL0", 2048, 0),
            ("4B", "cpu", 512, 0),
            ("0.8B", "MTL0", 512, 0),
        ]
    )
    for size, dev, n, i in specs:
        out = dest / f"{size}-{dev}-{n}-{i + 1}.json"
        order = [ARMS[k] for k in ORDERS[i % 4]]
        row = (
            json.loads(out.read_text())
            if out.exists()
            else {
                "model": size,
                "device": dev,
                "input": n,
                "round": i + 1,
                "order": order,
                "runs": {},
            }
        )
        for arm in order:
            if arm in row["runs"]:
                continue
            start = i * 12000
            wall = time.time()
            awake = time.clock_gettime(time.CLOCK_UPTIME_RAW)
            result = run_arm(models[size], dev, arm, data[start : start + 50000], n, i)
            if (
                time.time() - wall - (time.clock_gettime(time.CLOCK_UPTIME_RAW) - awake)
                > 1
            ):
                raise RuntimeError("sleep interrupted a trial; rerun to resume")
            row["runs"][arm] = result
            save(out, row)
            print(
                out.stem,
                arm,
                result["followup"]["evaluated"],
                round(result["followup"]["seconds"], 3),
                flush=True,
            )
        rows = list(row["runs"].values())
        row["exact_ids"] = all(
            x["input_sha256"] == rows[0]["input_sha256"]
            and all(
                x[k]["output_ids"] == rows[0][k]["output_ids"]
                for k in ("first", "followup")
            )
            for x in rows
        )
        save(out, row)


if __name__ == "__main__":
    main()
