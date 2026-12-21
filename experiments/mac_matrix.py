"""Characterize resident single-sequence inference against the frozen llama.cpp build on M4."""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from datetime import datetime
from pathlib import Path

from research import CACHE, REFERENCE, ROOT, binary_id, save, sha
from workload import machine

OUT = ROOT / "results/mac-release"
WORK = CACHE / "mac-release"
QUANTS = ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0")
DEVICES = ("cpu", "MTL0")
LENGTHS = (1024, 4096, 8192, 16384, 32768)
INTERACTIVE_SECONDS = 60
MODEL_PREFIX = "Qwen3.5-0.8B-"


def corpus():
    source = Path(
        subprocess.check_output(
            ["python3", "engine/source.py"], cwd=ROOT, text=True
        ).strip()
    )
    docs = [
        source / "README.md",
        *sorted((source / "docs").rglob("*.md")),
        *sorted((source / "src").rglob("*.cpp")),
    ]
    chunks = []
    total = 0
    for p in docs:
        data = (str(p.relative_to(source)) + "\n").encode() + p.read_bytes() + b"\n\n"
        chunks.append(data)
        total += len(data)
        if total >= 3_000_000:
            break
    path = WORK / "corpus.txt"
    path.write_bytes(b"".join(chunks))
    return path


def probe_pair(
    model, quant, device, length, corpus_path, build, *, reference_first=False
):
    result = {"quant": quant, "device": device, "context": length, "runs": {}}
    engines = (("project", build), ("reference", REFERENCE))
    for variant, folder in reversed(engines) if reference_first else engines:
        env = dict(
            os.environ,
            LAB_PACKED_Q4="0",
            LAB_VARIANT="stock" if variant == "reference" else "mojo",
            DYLD_LIBRARY_PATH=str(folder.resolve()),
        )
        env.pop("LAB_REPACK_CACHE", None)
        if variant == "project" and device == "cpu":
            env["LAB_REPACK_CACHE"] = str(CACHE / "packed-weights")
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            data = Path(tmp) / "data.json"
            with (Path(tmp) / "run.log").open("w+") as log:
                cmd = [
                    CACHE / "obj/release-probe",
                    model,
                    device,
                    str(length),
                    "32",
                    corpus_path,
                    data,
                ]
                start_wall = time.time()
                start_awake = time.clock_gettime(time.CLOCK_UPTIME_RAW)
                try:
                    subprocess.run(
                        cmd,
                        env=env,
                        stdout=log,
                        stderr=log,
                        check=True,
                        timeout=3600,
                    )
                except (
                    subprocess.TimeoutExpired,
                    subprocess.CalledProcessError,
                ) as e:
                    log.seek(0)
                    result["runs"][variant] = {
                        "error": str(e),
                        "detail": log.read()[-1600:],
                    }
                    continue
            r = json.loads(data.read_text())
            r["suspended_s"] = max(
                0,
                (time.time() - start_wall)
                - (time.clock_gettime(time.CLOCK_UPTIME_RAW) - start_awake),
            )
            result["runs"][variant] = r
    a, b = result["runs"].values()
    result["exact"] = all("error" not in r for r in (a, b)) and all(
        a[k] == b[k]
        for k in ("input_sha256", "ids", "prompt_snapshot", "final_snapshot")
    )
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, default=CACHE / "build/bin")
    ap.add_argument("--series", default="matrix")
    ap.add_argument(
        "--case",
        nargs=3,
        metavar=("QUANT", "DEVICE", "CONTEXT"),
        help="measure one pinned workload in this series",
    )
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument(
        "--recheck-sleep",
        action="store_true",
        help="repeat measurements interrupted by a macOS sleep transition",
    )
    args = ap.parse_args()
    WORK.mkdir(exist_ok=True)
    path = corpus()
    model_manifest = json.loads((OUT / "weights.json").read_text())
    dest = OUT / args.series
    dest.mkdir(exist_ok=True)
    hardware = {
        "match": machine(),
        "os_build": subprocess.check_output(
            ["sw_vers", "-buildVersion"], text=True
        ).strip(),
        "devices": list(DEVICES),
        "threads": 4,
        "flash_attention": "on",
        "mtp": False,
    }
    if hardware["match"] is None:
        raise RuntimeError("macOS hardware identification failed")
    host_file = OUT / (args.series + "-hardware.json")
    previous_host = OUT / "hardware.json" if args.series == "matrix" else host_file
    if previous_host.exists() and json.loads(previous_host.read_text()) != hardware:
        raise ValueError("release machine differs from the original measurements")
    if not host_file.exists():
        save(host_file, hardware)
    signature = {
        "corpus": sha(path),
        "probe": sha(CACHE / "obj/release-probe"),
        "reference": binary_id(REFERENCE),
        "build": binary_id(args.build),
        "weights": sha(OUT / "weights.json"),
        "output_tokens": 32,
        "smoke_context": 128,
        "deep_contexts": LENGTHS,
        "interactive_ttft_s": INTERACTIVE_SECONDS,
    }
    signature = json.loads(json.dumps(signature))
    meta = dest / "environment.json"
    if meta.exists() and json.loads(meta.read_text()) != signature:
        raise ValueError("changed run inputs; use a fresh series")
    if not meta.exists():
        save(meta, signature)
    verified = set()

    def measure(q, d, length, target=None):
        target = target or dest / f"{q}-{d}-{length}.json"
        if target.exists():
            return json.loads(target.read_text())
        name = MODEL_PREFIX + q + ".gguf"
        model = CACHE / "models" / name
        if name not in verified:
            if sha(model) != model_manifest["files"][name]["sha256"]:
                raise ValueError(f"wrong weight hash: {name}")
            verified.add(name)
        result = probe_pair(model, q, d, length, path, args.build)
        save(target, result)
        print(
            q,
            d,
            length,
            result["exact"],
            round(result["runs"]["project"].get("ttft_s", -1), 2),
            flush=True,
        )
        return result

    if args.recheck_sleep:
        audit_path = OUT / (args.series + "-sleep.json")
        if audit_path.exists():
            audit = json.loads(audit_path.read_text())
        else:
            # Per-pair completion mtimes bracket the two serialized fresh processes.
            files = sorted(
                (f for f in dest.glob("*.json") if f != meta),
                key=lambda f: f.stat().st_mtime,
            )
            if not files:
                raise ValueError("nothing to audit")
            previous = meta.stat().st_mtime
            events = []
            with subprocess.Popen(
                ["pmset", "-g", "log"],
                stdout=subprocess.PIPE,
                text=True,
                errors="replace",
            ) as proc:
                for line in proc.stdout:
                    match = re.match(
                        r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d [+-]\d{4})\s+Sleep\s+Entering Sleep",
                        line,
                    )
                    if match:
                        stamp = datetime.strptime(
                            match[1], "%Y-%m-%d %H:%M:%S %z"
                        ).timestamp()
                        if previous - 1 <= stamp <= files[-1].stat().st_mtime + 1:
                            events.append((stamp, match[1]))
                if proc.wait():
                    raise RuntimeError("power history unavailable")
            audit = {}
            for f in files:
                end = f.stat().st_mtime
                during = [s for epoch, s in events if previous - 1 <= epoch <= end + 1]
                if during:
                    audit[f.name] = {"sleep_transitions": during}
                previous = end
            save(audit_path, audit)
        archive = dest / "sleep-interrupted"
        archive.mkdir(exist_ok=True)
        for name, entry in audit.items():
            if entry.get("rechecked"):
                continue
            canonical = dest / name
            original = json.loads(canonical.read_text())
            if not (archive / name).exists():
                save(archive / name, original)
            for attempt in range(1, 101):
                trial = archive / f"repeat-{attempt}-{name}"
                r = measure(
                    original["quant"], original["device"], original["context"], trial
                )
                if not r["exact"]:
                    raise RuntimeError(
                        f"awake recheck failed its reference comparison: {name}"
                    )
                if any(v["suspended_s"] > 1 for v in r["runs"].values()):
                    continue
                fields = ("input_sha256", "ids", "prompt_snapshot", "final_snapshot")
                for engine, old in original["runs"].items():
                    if "error" not in old and any(
                        old[k] != r["runs"][engine][k] for k in fields
                    ):
                        raise RuntimeError(
                            f"repeat differs from original numerical capture: {name}"
                        )
                save(canonical, r)
                entry.update(rechecked=True, attempt=attempt)
                save(audit_path, audit)
                break
            else:
                raise RuntimeError("no awake measurement obtained")
        print("Sleep audit", audit, flush=True)
        return

    if args.case:
        q, d, length = args.case
        if (
            MODEL_PREFIX + q + ".gguf" not in model_manifest["files"]
            or d not in DEVICES
        ):
            ap.error("select a text quant from the manifest and device cpu or MTL0")
        if not length.isdecimal() or not 64 <= int(length) <= 262144:
            ap.error("a case needs a context between 64 and 262144 tokens")
        measure(q, d, int(length))
        return
    for n in model_manifest["files"]:
        q = n.removeprefix(MODEL_PREFIX).removesuffix(".gguf")
        for d in DEVICES:
            measure(q, d, 128)
    if args.smoke_only:
        return
    for length in LENGTHS:
        for q in QUANTS:
            for d in DEVICES:
                measure(q, d, length)
    for d in DEVICES:
        for length in (65536, 131072, 262144):
            row = measure("Q4_K_M", d, length)
            if (
                not row["exact"]
                or row["runs"]["project"]["ttft_s"] > INTERACTIVE_SECONDS
            ):
                break


if __name__ == "__main__":
    main()
