"""Plot the paired prefix, lookup-decoding and extended-context measurements."""

import argparse
import json
import random
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from prefix_study import DEFAULT, ROOT
from research import save

BLUE, LIGHT, DARK = "#17658a", "#90c6dd", "#985010"
STOCK = "pristine llama.cpp"


def load(path):
    return json.loads(path.read_text())


def paired(values):
    """Ratios share a prompt and a round. Resample whole pairs within this series."""
    rng = random.Random(4815)
    low, high = np.percentile(
        [median(rng.choices(values, k=len(values))) for _ in range(10000)], [2.5, 97.5]
    )
    return {
        "median_ratio": median(values),
        "range": [min(values), max(values)],
        "bootstrap_95": [float(low), float(high)],
        "faster": sum(x > 1 for x in values),
        "pairs": len(values),
    }


def figure(fig, dest):
    for ax in fig.axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.18)
        ax.set_axisbelow(True)
    fig.savefig(dest, bbox_inches="tight", dpi=170)
    plt.close(fig)


def prefixes(b):
    def rows(size, d, n):
        return [load(p) for p in sorted(b.glob(f"{size}-{d}-{n}-*.json"))]

    primary = rows("4B", "MTL0", 512)
    assert len(primary) == 8 and all("exact_ids" in r for r in primary)
    summary = {}
    series = {}
    for label, size, d, n in (
        ("short", "4B", "MTL0", 128),
        ("primary", "4B", "MTL0", 512),
        ("long", "4B", "MTL0", 2048),
        ("cpu", "4B", "cpu", 512),
        ("small", "0.8B", "MTL0", 512),
    ):
        records = rows(size, d, n)
        assert all(len(r["runs"]) == 4 for r in records) and records
        series[label] = records
        entry = {
            "rounds": len(records),
            "exact_rounds": sum(r["exact_ids"] for r in records),
            "arms": {},
        }
        for arm in records[0]["runs"]:
            runs = [r["runs"][arm] for r in records]
            entry["arms"][arm] = {
                k: median(x["followup"][k] for x in runs)
                for k in ("seconds", "prompt_s", "decode_s", "evaluated", "reused")
            }
            entry["arms"][arm].update(
                first_seconds=median(x["first"]["seconds"] for x in runs),
                total_seconds=median(
                    x["first"]["seconds"] + x["followup"]["seconds"] for x in runs
                ),
                peak_MiB=median(x["peak_physical_bytes"] / 2**20 for x in runs),
            )
        summary[label] = entry

    def ratios(a, b, turns):
        return [
            sum(r["runs"][a][t]["seconds"] for t in turns)
            / sum(r["runs"][b][t]["seconds"] for t in turns)
            for r in primary
        ]

    summary["paired"] = {
        name: paired(ratios(a, b, turns))
        for name, a, b, turns in [
            ("project_followup", "project-off", "project-on", ["followup"]),
            ("reference_followup", "reference-off", "reference-on", ["followup"]),
            ("project_two_turns", "project-off", "project-on", ["first", "followup"]),
            ("matched_engine_followup", "reference-on", "project-on", ["followup"]),
        ]
    }
    fig, axes = plt.subplots(
        1, 2, figsize=(8.6, 3.7), sharey=True, layout="constrained"
    )
    for ax, build, title in zip(
        axes, ("project", "reference"), ("Mojo project", STOCK)
    ):
        times = [
            [r["runs"][build + "-" + m]["followup"]["seconds"] for m in ("off", "on")]
            for r in primary
        ]
        for pair in times:
            ax.plot([0, 1], pair, "o-", color=LIGHT, lw=1.1, ms=3)
        ax.plot(
            [0, 1],
            np.median(times, axis=0),
            "o-",
            color=BLUE,
            lw=3,
            label="Median per setting",
        )
        ax.set(
            xticks=[0, 1],
            xticklabels=["Reuse off", "Reuse on"],
            xlim=(-0.2, 1.2),
            title=title,
            ylim=(0, None),
        )
    axes[0].set_ylabel("Follow-up request (seconds)")
    axes[1].legend(frameon=False)
    fig.suptitle("Qwen3.5-4B on M4 Metal · eight matched follow-ups")
    figure(fig, b / "paired-followups.png")
    fig, axes = plt.subplots(
        1, 3, figsize=(9.6, 3.9), sharey=True, layout="constrained"
    )
    for ax, key in zip(axes, ("short", "primary", "long")):
        rec = series[key]
        a = summary[key]["arms"]
        off, on = [a["project-" + m] for m in ("off", "on")]
        pre = [off["prompt_s"], on["prompt_s"]]
        gen = [off["decode_s"], on["decode_s"]]
        ax.bar([0, 1], pre, color=BLUE, label="Prompt evaluation")
        ax.bar([0, 1], gen, bottom=pre, color="#e6a451", label="Generation")
        ax.set(
            xticks=[0, 1],
            xticklabels=["Off", "On"],
            title=f"{rec[0]['input']:,} initial tokens · n={len(rec)}",
        )
    axes[0].set_ylabel("Server time on follow-up (seconds)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    fig.suptitle("Where prompt reuse saves time · Qwen3.5-4B on M4 Metal")
    figure(fig, b / "work-by-context.png")
    return summary


def lookup(b):
    rounds = [load(p) for p in sorted((b / "ngram").glob("round-*.json"))]
    assert rounds and all("exact_ids" in r for r in rounds)
    summary = {}
    fig, axes = plt.subplots(
        1, 2, figsize=(8.2, 3.7), layout="constrained", sharey=True
    )
    for key, ax, title in zip(
        ("copy", "new"), axes, ("Verbatim continuation", "New prose")
    ):
        entry = {"exact_rounds": sum(r["exact_ids"][key] for r in rounds), "arms": {}}
        for build, label, color, offset in [
            ("project", "Project", BLUE, -0.18),
            ("reference", STOCK, DARK, 0.18),
        ]:
            vals = []
            for position, mode in enumerate(("off", "on")):
                runs = [r["runs"][build + "-" + mode][key] for r in rounds]
                n = sum(x["timings"].get("draft_n", 0) for x in runs)
                acc = sum(x["timings"].get("draft_n_accepted", 0) for x in runs)
                times = [x["seconds"] for x in runs]
                ax.scatter(
                    position + offset + np.linspace(-0.06, 0.06, len(times)),
                    times,
                    s=16,
                    facecolor="white",
                    edgecolor=color,
                    zorder=3,
                )
                vals.append(median(times))
                entry["arms"][build + "-" + mode] = {
                    "seconds": median(times),
                    "decode_tps": median(
                        x["timings"]["predicted_per_second"] for x in runs
                    ),
                    "accepted": acc,
                    "proposed": n,
                }
            pairs = [
                r["runs"][build + "-off"][key]["seconds"]
                / r["runs"][build + "-on"][key]["seconds"]
                for r in rounds
            ]
            entry[build + "_paired"] = paired(pairs)
            ax.bar(np.arange(2) + offset, vals, 0.34, label=label, color=color)
        summary[key] = entry
        ax.set(xticks=[0, 1], xticklabels=["Regular", "N-gram lookup"], title=title)
    axes[0].set_ylabel("Complete 64-token request (seconds)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncols=2,
        frameon=False,
    )
    fig.suptitle("Prompt lookup depends on what the model generates · M4 Metal")
    figure(fig, b / "lookup-decoding.png")
    return summary


def contexts(b):
    previous = ROOT / "results/checkpoints/Qwen3.5-4B-Q4_K_M"
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), layout="constrained")
    for arm, label, color in (("project", "Project", BLUE), ("reference", STOCK, DARK)):
        for ax, metric in zip(axes, ("ttft_s", "decode_tps")):
            values = []
            lengths = [128, 1024, 4096, 8192]
            for n in lengths:
                folder = previous if n < 8192 else b / "extended-context"
                rows = [load(p) for p in folder.glob(f"MTL0-{n}-*.json")]
                assert rows and all(r["exact"] for r in rows)
                values.append(median(r["runs"][arm][metric] for r in rows))
            ax.plot(lengths, values, "o-", color=color, label=label)
            ax.set_xscale("log", base=2)
            ax.set(
                xticks=lengths,
                xticklabels=["128", "1K", "4K", "8K"],
                xlabel="Total context (log₂ scale, 32 outputs)",
            )
    axes[0].set_ylabel("Time to first token (seconds)")
    axes[1].set_ylabel("Decode (tokens/second)")
    axes[1].legend(frameon=False)
    fig.suptitle("Fresh document inference · Qwen3.5-4B on M4 Metal")
    figure(fig, b / "native-context.png")


def capacity(b):
    """Show run-to-run spread for the same prompt across local formats and runtimes."""
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained")
    native = load(b / "gguf-short.json")["trials"]
    repeat_gguf = b / "gguf-repeat.json"
    if repeat_gguf.exists():
        native.extend(load(repeat_gguf)["trials"])
    labels = []
    for size, runtime in (
        ("0.8B", "GGUF / HTTP"),
        ("0.8B", "MLX"),
        ("4B", "GGUF / HTTP"),
        ("9B", "MLX"),
    ):
        labels.append(f"{size} · {runtime}")
        if runtime == "MLX":
            files = [b / f"mlx-{size.lower()}.json"]
            repeat = b / f"mlx-{size.lower()}-repeat.json"
            if repeat.exists():
                files.append(repeat)
            rows = [
                s
                for file in files
                for s in load(file)["samples"]
                if s["case"] == "short"
            ]
            assert all(s["input"] == 19 and len(s["ids"]) == 32 for s in rows)
            latency, color = "seconds", DARK
        else:
            rows = [
                s
                for r in native
                if r["device"] == "MTL0" and r["model"].endswith("-" + size)
                for s in r["samples"]
            ]
            assert all(s["prompt_n"] == 19 and len(s["ids"]) == 32 for s in rows)
            latency, color = "elapsed_s", BLUE
        for ax, key in zip(axes, (latency, "decode_tps")):
            values = [s[key] for s in rows]
            y = len(labels) - 1
            ax.hlines(y, min(values), max(values), color=color, alpha=0.4)
            ax.scatter(
                values,
                y + np.linspace(-0.09, 0.09, len(values)),
                s=24,
                facecolor="white",
                edgecolor=color,
            )
            ax.scatter(median(values), y, marker="D", s=52, color=color, zorder=4)
    for ax, title, ticks in zip(
        axes,
        ("Complete request (seconds)", "Decode (tokens/s)"),
        ([0.25, 0.5, 1, 2, 4, 8, 16], [2, 5, 10, 20, 50, 100]),
    ):
        ax.set_xscale("log")
        ax.set_xticks(ticks, [str(x) for x in ticks])
        ax.set_yticks(range(len(labels)), labels)
        ax.set_ylim(len(labels) - 0.5, -0.5)
        ax.set_xlabel(title + " · log scale")
    fig.suptitle("Local Qwen3.5 · 19 input + 32 output tokens · diamonds mark medians")
    figure(fig, b / "local-capacity.png")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEFAULT)
    b = p.parse_args().output
    save(b / "summary.json", {"prefix": prefixes(b), "lookup": lookup(b)})
    contexts(b)
    capacity(b)


if __name__ == "__main__":
    main()
