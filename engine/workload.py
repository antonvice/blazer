"""Match an explicitly sized request to a measured, verified Mac release workload."""

import hashlib
import json
import os
import platform
import subprocess
from pathlib import Path


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def machine():
    if platform.system() != "Darwin":
        return None

    def sysctl(key):
        return subprocess.check_output(
            ["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL
        ).strip()

    try:
        return [
            platform.mac_ver()[0],
            os.uname().release,
            sysctl("hw.model"),
            sysctl("machdep.cpu.brand_string"),
            sysctl("hw.memsize"),
            sysctl("hw.ncpu"),
        ]
    except (OSError, subprocess.CalledProcessError):
        return None


def measured_metal_prefill(root, base, model_sha, shape):
    """Select an installed Metal overlay only for workloads that passed the paired speed gate."""
    record = root / "results/fresh-prefill/kernel-dispatch.json"
    overlay = root / ".cache/gdn-groups/metal-only"
    if not record.is_file() or not overlay.is_dir():
        return None
    table = json.loads(record.read_text())
    if (
        table["machine"] != base["machine"]
        or table["binaries"] != base["binaries"]
        or table["threads"] != base["threads"]
        or table["model"] != model_sha
    ):
        return None
    row = next((r for r in table["workloads"] if r["shape"] == shape), None)
    if row is None:
        return None
    entries = list(overlay.iterdir())
    expected = {
        "libggml-metal.dylib",
        "libggml-metal.1.dylib",
        "libggml-metal.1.2.0.dylib",
    }
    if {p.name for p in entries} != expected or len(
        {p.resolve() for p in entries}
    ) != 1:
        return None
    lib = overlay / "libggml-metal.dylib"
    if not lib.is_file() or digest(lib) != table["metal_sha256"]:
        return None
    return {**row, "library_dir": str(overlay), "measurement_file": str(record)}


def release_choice(plan, args, eligible, root, server):
    if args.input_tokens is None or args.mtp == "on" or args.attention == "off":
        return None
    host = machine()
    if not host:
        return None
    shape = [plan["context"], args.input_tokens, args.tokens]
    model_sha = None
    paths = [
        root / "results/mac-release/dispatch.json",
        *sorted((root / "results/checkpoints").glob("*/dispatch.json")),
    ]
    if "context_checkpoints" in plan:
        if getattr(args, "cache_prompt", False):
            return None
        paths = [root / "results/fresh-prefill/dispatch.json"]
    for path in paths:
        if not path.is_file():
            continue
        table = json.loads(path.read_text())
        if table.get("context_checkpoints") != plan.get("context_checkpoints"):
            continue
        if (
            "context_checkpoints" in plan
            and table["prompt_batch_size"] != plan["prompt_batch_size"]
        ):
            continue
        if host != table["machine"] or args.threads != table["threads"]:
            continue
        rows = [r for r in table["workloads"] if r["shape"] == shape]
        if not rows:
            continue
        if model_sha is None:
            model_sha = digest(Path(plan["model"]))
        rows = [r for r in rows if r["sha256"] == model_sha]
        if rows and all(
            (server.parent / name).is_file() and digest(server.parent / name) == sha
            for name, sha in table["binaries"].items()
        ):
            break
    else:
        return None
    times = {}
    for r in rows:
        device = r["device"]
        if device in eligible and (device != "cpu" or plan["cpu_weight_cache"]):
            times[device] = {
                "device": device,
                "seconds": r["seconds"],
                "attention": "on",
                "mtp": False,
                "packed": False,
                "weight_cache": device == "cpu",
                "ttft_s": r["ttft_s"],
                "decode_tps": r["decode_tps"],
                "observations": r.get("observations", 1),
                **(
                    {"peak_physical_mib": r["peak_physical_mib"]}
                    if "peak_physical_mib" in r
                    else {}
                ),
                **({"ttft_range_s": r["ttft_range_s"]} if "ttft_range_s" in r else {}),
            }
    if not times:
        return None
    winner = min(times.values(), key=lambda r: r["seconds"])
    result = {
        "device": winner["device"],
        "prompt_batch_size": table.get("prompt_batch_size", 512),
        "flash_attention": "on",
        "mtp_active": False,
        "packed_matvec": False,
        "device_reason": (
            "lowest measured model time at this exact workload"
            if len(times) > 1
            else "only eligible configuration measured at this exact workload"
        ),
        "excluded_measurements": {
            "cpu": "release measurements on CPU require --weight-cache"
        }
        if "cpu" in eligible
        and not plan["cpu_weight_cache"]
        and any(r["device"] == "cpu" for r in rows)
        else {},
        "mtp_reason": "standard greedy decoding used in the release comparison",
        "measured_by_device": times,
        "workload_measurement": table.get(
            "measurement",
            "Mac release measurements from fresh processes, timed from token submission",
        ),
        "measurement_file": str(path),
    }
    if (
        winner["device"] == "MTL0"
        and "context_checkpoints" not in plan
        and not getattr(args, "cache_prompt", False)
        and not os.environ.get("DYLD_LIBRARY_PATH")
    ):
        trial = measured_metal_prefill(root, table, model_sha, shape)
        if trial:
            result["metal_prefill"] = trial
    return result
