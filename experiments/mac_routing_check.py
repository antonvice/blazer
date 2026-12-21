"""Verify the released loader, exact workload selection, constraints and live calibration."""

import json
import subprocess
import sys
from pathlib import Path

from research import ROOT, save

OUT = ROOT / "results/mac-release"
launcher = [sys.executable, str(ROOT / "engine/launch.py")]


def explain(args):
    p = subprocess.run(
        launcher + args, capture_output=True, text=True, check=True, timeout=900
    )
    return json.loads(p.stdout)


def main():
    inventory = json.loads((OUT / "weights.json").read_text())
    named = {}
    for name in inventory["files"]:
        p = explain(["--file", name, "--device", "cpu", "--explain"])
        assert Path(p["model"]).name == name and p["architecture"] == "qwen35"
        named[name] = {
            "architecture": p["architecture"],
            "context_train": p["context_train"],
            "mtp": p["mtp"],
        }
    checks = []
    for quant in ("Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0"):
        args = [
            "--file",
            f"Qwen3.5-0.8B-{quant}.gguf",
            "--context",
            "4096",
            "--input-tokens",
            "4064",
            "--tokens",
            "32",
            "--weight-cache",
            "--mtp",
            "off",
        ]
        p = explain(args + ["--explain"])
        rows = p["measured_by_device"]
        assert (
            set(rows) == {"cpu", "MTL0"}
            and min(rows, key=lambda d: rows[d]["seconds"]) == p["device"]
        )
        assert p["input_tokens"] == 4064 and p["flash_attention"] == "on"
        assert p["prompt_batch_size"] == 512
        checks.append({"quant": quant, "winner": p["device"], "alternatives": rows})
    short = explain(
        [
            "--file",
            "Qwen3.5-0.8B-IQ4_XS.gguf",
            "--context",
            "128",
            "--input-tokens",
            "96",
            "--tokens",
            "32",
            "--weight-cache",
            "--mtp",
            "off",
            "--explain",
        ]
    )
    times = short["measured_by_device"]
    assert set(times) == {"cpu", "MTL0"} and short["device"] == min(
        times, key=lambda d: times[d]["seconds"]
    )
    no_cache = explain(
        ["--context", "4096", "--input-tokens", "4064", "--tokens", "32", "--explain"]
    )
    assert set(no_cache.get("measured_by_device", {})) == {"MTL0"}
    unknown = explain(
        ["--context", "4096", "--input-tokens", "4001", "--tokens", "32", "--explain"]
    )
    assert "no matching" in unknown["workload_measurement"]
    invalid = subprocess.run(
        launcher
        + [
            "--input-tokens",
            "1024",
            "--context",
            "1024",
            "--tokens",
            "32",
            "--explain",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode and "fit" in invalid.stderr
    args = [
        "--context",
        "512",
        "--input-tokens",
        "113",
        "--tokens",
        "8",
        "--attention",
        "on",
        "--weight-cache",
        "--mtp",
        "off",
    ]
    live = explain(args + ["--calibrate"])
    repeated = explain(args + ["--explain"])
    assert len(live["measured_by_device"]) == 2 and repeated["device"] == live["device"]
    assert (
        live["workload_measurement"]
        == "local server calibration at requested input length"
    )
    save(
        OUT / "routing.json",
        {
            "named_files": named,
            "deep": checks,
            "short_iq4_xs": {"winner": short["device"], "alternatives": times},
            "uncached": no_cache["device"],
            "unmeasured": unknown["workload_measurement"],
            "over_budget": invalid.stderr.strip(),
            "calibration": live["measured_by_device"],
        },
    )


if __name__ == "__main__":
    main()
