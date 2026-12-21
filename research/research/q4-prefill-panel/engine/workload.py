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


def release_choice(plan, args, eligible, root, server):
    path = root / "results/mac-release/dispatch.json"
    if (
        not path.is_file()
        or args.input_tokens is None
        or args.mtp == "on"
        or args.attention == "off"
    ):
        return None
    table = json.loads(path.read_text())
    if (
        not table.get("machine")
        or args.threads != table["threads"]
        or machine() != table["machine"]
    ):
        return None
    shape = [plan["context"], args.input_tokens, args.tokens]
    rows = [r for r in table["workloads"] if r["shape"] == shape]
    if not rows:
        return None
    # Hash only for an explicit workload lookup. Filenames alone do not identify weights.
    model_sha = digest(Path(plan["model"]))
    rows = [r for r in rows if r["sha256"] == model_sha]
    if not rows or any(
        not (server.parent / name).is_file() or digest(server.parent / name) != sha
        for name, sha in table["binaries"].items()
    ):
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
                **({"ttft_range_s": r["ttft_range_s"]} if "ttft_range_s" in r else {}),
            }
    if not times:
        return None
    winner = min(times.values(), key=lambda r: r["seconds"])
    return {
        "device": winner["device"],
        "prompt_batch_size": 512,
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
        "workload_measurement": "Mac release measurements from fresh processes, timed from token submission",
        "measurement_file": str(path),
    }
