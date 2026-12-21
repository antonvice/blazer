"""Generate the Mac release tables, local dispatch choices, and plots from complete measurements."""

import argparse
import csv
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mac_matrix import DEVICES, INTERACTIVE_SECONDS, LENGTHS, MODEL_PREFIX, OUT, QUANTS
from research import save


def fmt_time(sec):
    return f"{sec:.2f}" if sec < 10 else f"{sec:.1f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--series", default="matrix")
    args = ap.parse_args()
    folder = OUT / args.series
    output = OUT if args.series in ("matrix", "final-matrix") else folder / "report"
    output.mkdir(exist_ok=True)
    manifest = json.loads((OUT / "weights.json").read_text())
    meta = json.loads((folder / "environment.json").read_text())
    host_file = OUT / (args.series + "-hardware.json")
    if args.series == "matrix" and not host_file.exists():
        host_file = OUT / "hardware.json"
    hardware = json.loads(host_file.read_text())
    rows = [
        json.loads(p.read_text())
        for p in sorted(folder.glob("*.json"))
        if p.name != "environment.json"
    ]
    keyed = {(r["quant"], r["device"], r["context"]): r for r in rows}
    repeat_file = OUT / "q4-metal-32k.json"
    repeat_cells = []
    if repeat_file.exists():
        audit = json.loads(repeat_file.read_text())
        if audit["samples"][0]["series"] == args.series:
            for entry in audit["samples"]:
                cell = OUT / entry["series"] / "Q4_K_M-MTL0-32768.json"
                sample = json.loads(cell.read_text())
                if (
                    not sample["exact"]
                    or sample["runs"]["project"]["ttft_s"] != entry["project"]
                ):
                    raise ValueError(
                        "repeat record differs from its source observation"
                    )
                repeat_cells.append(sample["runs"]["project"])
    names = [
        n.removeprefix(MODEL_PREFIX).removesuffix(".gguf") for n in manifest["files"]
    ]
    required = (
        {(q, d, 128) for q in names for d in DEVICES}
        | {(q, d, n) for q in QUANTS for d in DEVICES for n in LENGTHS}
        | {("Q4_K_M", d, 65536) for d in DEVICES}
    )
    if not required.issubset(keyed):
        raise ValueError(f"unfinished matrix: {sorted(required - keyed.keys())}")
    choices = []
    csvrows = []
    for r in rows:
        q, d, n = r["quant"], r["device"], r["context"]
        for name, t in r["runs"].items():
            summary = {
                "quant": q,
                "device": d,
                "context": n,
                "engine": name,
                "exact": r["exact"],
            }
            if "error" not in t:
                summary.update(
                    input=t["input"],
                    output=t["output"],
                    ttft_s=t["ttft_s"],
                    decode_tps=t["decode_tps"],
                    peak_mib=t["peak_physical_bytes"] / 2**20,
                    resident_mib=t["resident_bytes"] / 2**20,
                )
                if r["exact"] and name == "project":
                    choices.append(
                        {
                            "sha256": manifest["files"][MODEL_PREFIX + q + ".gguf"][
                                "sha256"
                            ],
                            "shape": [n, t["input"], t["output"]],
                            "device": d,
                            "ttft_s": t["ttft_s"],
                            "decode_tps": t["decode_tps"],
                            "seconds": t["ttft_s"]
                            + (t["output"] - 1) / t["decode_tps"],
                        }
                    )
            else:
                summary["error"] = t["error"]
            csvrows.append(summary)
    with (output / "measurements.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "quant",
                "device",
                "context",
                "engine",
                "exact",
                "input",
                "output",
                "ttft_s",
                "decode_tps",
                "peak_mib",
                "resident_mib",
                "error",
            ],
        )
        writer.writeheader()
        writer.writerows(csvrows)
    if repeat_cells:
        # Pick an actual observation representing median total time; keep the latency range.
        ordered = sorted(
            repeat_cells, key=lambda run: run["ttft_s"] + 31 / run["decode_tps"]
        )
        typical = ordered[len(ordered) // 2]
        q4_sha = manifest["files"][MODEL_PREFIX + "Q4_K_M.gguf"]["sha256"]
        choice = next(
            c
            for c in choices
            if c["sha256"] == q4_sha
            and c["device"] == "MTL0"
            and c["shape"][0] == 32768
        )
        choice.update(
            ttft_s=typical["ttft_s"],
            decode_tps=typical["decode_tps"],
            seconds=typical["ttft_s"] + 31 / typical["decode_tps"],
            observations=len(ordered),
            ttft_range_s=[
                min(r["ttft_s"] for r in ordered),
                max(r["ttft_s"] for r in ordered),
            ],
        )
    save(
        output / "dispatch.json",
        {
            "machine": hardware["match"],
            "threads": 4,
            "binaries": meta["build"],
            "workloads": choices,
        },
    )
    deep = [r for r in rows if r["context"] > 128]
    text = [
        f"# Qwen3.5-0.8B on {hardware['match'][3]}",
        "",
        f"Release weights come from `{manifest['repository']}@{manifest['revision']}`. The default file is `Qwen3.5-0.8B-Q4_K_M.gguf`. All tests use one sequence, four CPU threads, flash attention on and MTP off. CPU uses verified file-backed weights. [Pinned files and digests]({os.path.relpath(OUT / 'weights.json', output)}) · [Per-engine timings and memory](measurements.csv)",
        "",
        "## Choosing a configuration",
        "",
        "Each context budget includes 32 generated tokens. A 32,768-token window therefore consumes 32,736 actual input tokens. The two-device comparison below uses the time to produce all 32 tokens. It applies to a loaded model with pretokenized input.",
        "",
        "| Quant | Context | CPU TTFT | Metal TTFT | CPU decode | Metal decode | CPU / Metal peak MiB | Faster for 32 output tokens |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for q in QUANTS:
        for n in sorted({z["context"] for z in deep if z["quant"] == q}):
            a, b = [keyed.get((q, d, n), {}) for d in DEVICES]
            p, g = [z.get("runs", {}).get("project", {}) for z in (a, b)]

            def metric(z, k, formatter):
                return formatter(z[k]) if k in z else "—"

            eligible = [
                (v["ttft_s"] + 31 / v["decode_tps"], device)
                for z, v, device in ((a, p, "CPU"), (b, g, "Metal"))
                if z.get("exact")
            ]
            winner = min(eligible)[1] if len(eligible) == 2 else "—"
            text.append(
                f"| {q} | {n:,} | {metric(p, 'ttft_s', fmt_time)} | {metric(g, 'ttft_s', fmt_time)} | {metric(p, 'decode_tps', lambda v: f'{v:.1f}')} | {metric(g, 'decode_tps', lambda v: f'{v:.1f}')} | {metric(p, 'peak_physical_bytes', lambda v: f'{v / 2**20:.0f}')} / {metric(g, 'peak_physical_bytes', lambda v: f'{v / 2**20:.0f}')} | {winner} |"
            )
    text += [
        "",
        "TTFT is seconds from submitting token IDs to the first greedy ID, with model load, tokenization, HTTP and diagnostic state copies timed separately or excluded. Decode is tokens per second for the subsequent 31 steps. Peak physical footprint includes process start and diagnostic captures. RSS after generation is also in the CSV. Each cell ran the project once, then the unmodified reference once. Host load and run order can affect the timings.",
        "",
        "![Prompt latency and decode throughput](context.png)",
        "",
        "## Practical Q4_K_M context",
        "",
    ]
    for d in DEVICES:
        completed = sorted(
            (
                r
                for r in deep
                if r["device"] == d and r["quant"] == "Q4_K_M" and r["exact"]
            ),
            key=lambda r: r["context"],
        )
        below = [
            r["context"]
            for r in completed
            if r["runs"]["project"]["ttft_s"] <= INTERACTIVE_SECONDS
        ]
        above = [
            r["context"]
            for r in completed
            if r["runs"]["project"]["ttft_s"] > INTERACTIVE_SECONDS
        ]
        text.append(
            f"- {d}: largest tested window within {INTERACTIVE_SECONDS} seconds to first token is {max(below, default=0):,}. Largest numerically verified window is {max((r['context'] for r in completed), default=0):,}. First measured over budget: {min(above) if above else 'none'}."
        )
    if repeat_cells:
        seconds = [t["ttft_s"] for t in repeat_cells]
        text += [
            "",
            "Q4_K_M at 32K on Metal took "
            + ", ".join(f"{t:.1f} s" for t in seconds)
            + f" across {len(seconds)} fresh runs. {sum(t <= INTERACTIVE_SECONDS for t in seconds)} met the one-minute target. "
            + "The table shows the original run. The open markers at 32K on the context chart show the repeats. The launcher uses the observation with median total generation time. [Repeated measurements](q4-metal-32k.json)",
        ]
    text += [
        "",
        "The sweep tested through 65,536 on each device, then doubled while within the interactive time budget and the checkpoint’s native 262,144-token window. The interactive cutoff is an explicit deployment choice. A time-budget crossing leaves higher capacity untested.",
        "",
        "## Full inventory",
        "",
        "| Text GGUF | MiB | CPU | Metal |",
        "|---|---:|---|---|",
    ]
    for name, info in manifest["files"].items():
        q = name.removeprefix(MODEL_PREFIX).removesuffix(".gguf")
        verdict = ["exact" if keyed[q, d, 128]["exact"] else "failed" for d in DEVICES]
        text.append(
            f"| {q} | {info['bytes'] / 2**20:.0f} | {verdict[0]} | {verdict[1]} |"
        )
    text += [
        "",
        "Every cell compares input IDs, all generated IDs, full-vocabulary FP32 logits and serialized recurrent state after the prompt and at the final measured generation position, against pinned llama.cpp on the same device. The inputs are different-length prefixes of real documentation and source files from the pinned llama.cpp tree with a retrieval question appended. Equality measures implementation correctness on these inputs. This suite does not score long-context comprehension or quality relative to BF16.",
        "",
        "[Numerical captures and binary hashes]("
        + os.path.relpath(folder, output)
        + f") · [Release test driver]({os.path.relpath(Path(__file__).with_name('mac_matrix.py'), output)})",
    ]
    (output / "MATRIX.md").write_text("\n".join(text) + "\n")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    colors = ["#237b74", "#a04c36", "#7259a6", "#557391"]
    for q, c in zip(QUANTS, colors):
        for d in DEVICES:
            rs = sorted(
                (
                    r
                    for r in deep
                    if r["quant"] == q and r["device"] == d and r["exact"]
                ),
                key=lambda r: r["context"],
            )
            for ax, k in zip(axes, ("ttft_s", "decode_tps")):
                ax.plot(
                    [r["context"] / 1024 for r in rs],
                    [r["runs"]["project"][k] for r in rs],
                    "o-" if d == "cpu" else "s--",
                    color=c,
                    ms=3,
                    label=f"{q} {'CPU' if d == 'cpu' else 'Metal'}",
                )
    axes[0].axhline(INTERACTIVE_SECONDS, color="grey", lw=0.8)
    axes[0].text(
        0.015,
        INTERACTIVE_SECONDS,
        "60 s target",
        color="#5b646c",
        transform=axes[0].get_yaxis_transform(),
        va="bottom",
        fontsize=8,
    )
    axes[0].set_yscale("log")
    for ax, title, y in zip(
        axes,
        ["Time to first token", "Generation after prefill"],
        ["Seconds (log scale)", "Tokens/s"],
    ):
        ax.set_xscale("log", base=2)
        ticks = sorted({r["context"] // 1024 for r in deep})
        ax.set_xticks(ticks, [f"{n}K" for n in ticks])
        ax.set_xlabel("Context budget (tokens)")
        ax.set_ylabel(y)
        ax.set_title(title)
        ax.grid(alpha=0.22)
    for ax, key in zip(axes, ("ttft_s", "decode_tps")):
        if repeat_cells:
            values = [r[key] for r in repeat_cells]
            ax.vlines(32, min(values), max(values), color=colors[0], alpha=0.6)
            ax.scatter(
                [32] * len(values),
                values,
                facecolors="white",
                edgecolors=colors[0],
                s=18,
                zorder=3,
            )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(output / "context.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, d in zip(axes, DEVICES):
        measured = sorted(
            (
                r
                for r in deep
                if r["quant"] == "Q4_K_M" and r["device"] == d and r["exact"]
            ),
            key=lambda r: r["context"],
        )
        lengths = [r["context"] // 1024 for r in measured]
        latency, footprint = [], []
        for row in measured:
            a, b = (row["runs"][key] for key in ("reference", "project"))
            ta, tb = (v["ttft_s"] + (v["output"] - 1) / v["decode_tps"] for v in (a, b))
            latency.append(100 * (tb / ta - 1))
            footprint.append(
                100 * (b["peak_physical_bytes"] / a["peak_physical_bytes"] - 1)
            )
        ax.axhline(0, color="#657079", linewidth=0.8)
        ax.plot(lengths, latency, "o-", label="Model time, 32 outputs", color="#287b72")
        ax.plot(
            lengths, footprint, "s--", label="Peak physical footprint", color="#805c92"
        )
        ax.set(
            xscale="log",
            xticks=lengths,
            xticklabels=[str(n) for n in lengths],
            xlabel="Context budget (Ki tokens)",
            title="CPU" if d == "cpu" else "Metal",
        )
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Change from pinned llama.cpp (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False
    )
    fig.suptitle(f"Q4_K_M on {hardware['match'][3]}  ·  lower values favor the project")
    fig.tight_layout(rect=(0, 0.1, 1, 0.98))
    fig.savefig(output / "q4-vs-llama.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    main()
