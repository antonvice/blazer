"""Matched, balanced PP128/TG128 runs. Keep every sample and process peak RSS."""

import argparse
import csv
import json
import os
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--quant",
        choices=("Q4_0", "Q4_K_M", "Q8_0"),
        help="refresh only this quantization in the existing results file",
    )
    parser.add_argument(
        "--recheck",
        choices=("prefill", "decode"),
        help="repeat one CPU phase in six independent pairs and a separate output file",
    )
    args = parser.parse_args()
    only, recheck = args.quant, args.recheck
    if recheck and not only:
        parser.error("--recheck needs one --quant")
    target = ROOT / "results/inference"
    target.mkdir(parents=True, exist_ok=True)
    output = target / (f"recheck-{only}-{recheck}.csv" if recheck else "throughput.csv")
    with output.with_suffix(".tmp").open("w") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["quant", "device", "round", "engine", "phase", "trial", "tok_s", "peak_rss_bytes"]
        )
        if only and not recheck and output.exists():
            with output.open() as previous:
                reader = csv.reader(previous)
                next(reader)
                writer.writerows(r for r in reader if r[0] != only)
        for quant in [only] if only else ["Q4_0", "Q4_K_M", "Q8_0"]:
            for device in ["cpu"] if recheck else ["cpu", "metal"]:
                variants = ["stock", "mojo"]
                if device == "cpu" and not recheck:
                    variants.append("mojo-packed")
                for trial in range(6 if recheck else 4):
                    order = variants if trial % 2 == 0 else variants[::-1]
                    for engine in order:
                        bench = (
                            CACHE
                            / ("stock-bin" if engine == "stock" else "build/bin")
                            / "llama-bench"
                        )
                        argv = [
                            str(bench),
                            "-m",
                            str(CACHE / "models" / f"Qwen3.5-0.8B-{quant}.gguf"),
                            "-dev",
                            "none" if device == "cpu" else "MTL0",
                            "-ngl",
                            "0" if device == "cpu" else "999",
                            "-nkvo",
                            str(int(device == "cpu")),
                            "-nopo",
                            str(int(device == "cpu")),
                            "-p",
                            "0" if recheck == "decode" else "128",
                            "-n",
                            "0" if recheck == "prefill" else "128",
                            "-t",
                            "4",
                            "-b",
                            "128",
                            "-ub",
                            "128",
                            "-fa",
                            "on",
                            "-r",
                            "2",
                            "-o",
                            "json",
                        ]
                        result = subprocess.run(
                            ["/usr/bin/time", "-l", *argv],
                            text=True,
                            capture_output=True,
                            check=False,
                            env={
                                **os.environ,
                                "LAB_VARIANT": engine,
                                "LAB_PACKED_Q4": str(int(engine == "mojo-packed")),
                            },
                        )
                        if result.returncode:
                            raise RuntimeError(result.stderr[-3500:])
                        rss = int(re.search(r"(\d+)\s+maximum resident set size", result.stderr)[1])
                        for row in json.loads(result.stdout):
                            if row["n_threads"] != 4 or row["devices"] != (
                                "none" if device == "cpu" else "MTL0"
                            ):
                                raise RuntimeError("unexpected dispatch")
                            phase = "prefill" if row["n_prompt"] else "decode"
                            for i, v in enumerate(row["samples_ts"]):
                                writer.writerow([quant, device, trial, engine, phase, i, v, rss])
                        file.flush()
                        print(quant, device, trial, engine, flush=True)
    output.with_suffix(".tmp").replace(output)


if __name__ == "__main__":
    main()
