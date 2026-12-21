"""Plot all paired observations for a completed inference experiment."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--confirmation", action="store_true", help="plot a repeat of the fixed workload")
    args = parser.parse_args()
    pairs_file = "confirmation.json" if args.confirmation else "pairs.json"
    pairs = json.loads((args.trial / pairs_file).read_text())
    meta = json.loads((args.trial / "manifest.json").read_text())
    decision_file = "confirmation-summary.json" if args.confirmation else "result.json"
    decision = json.loads((args.trial / decision_file).read_text())
    if len(pairs) != meta["pairs"]:
        raise ValueError("incomplete paired experiment")
    scales = [
        ("Two requests", "seconds", lambda row: sum(s["seconds"] for s in row["runs"])),
        ("Peak physical footprint", "MiB", lambda row: row["peak_physical"] / 2**20),
        ("Resident after requests", "MiB", lambda row: row["rss"] / 2**20),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.4))
    colors = ["#5b6978", "#077c6f"]
    for ax, (label, unit, metric) in zip(axes, scales):
        for a, b in pairs:
            ax.plot([0, 1], [metric(a), metric(b)], color="#b4c0c6", linewidth=1, alpha=0.85)
        vals = [[metric(p[j]) for p in pairs] for j in (0, 1)]
        for j in [0, 1]:
            ax.scatter([j] * len(pairs), vals[j], s=22, color=colors[j], zorder=3)
            ax.hlines(median(vals[j]), j - 0.16, j + 0.16, color=colors[j], lw=3, zorder=4)
        ax.set(
            xlim=(-0.38, 1.38),
            ylim=(0, None),
            xticks=[0, 1],
            xticklabels=[meta["incumbent"]["name"], "Candidate"],
            title=label,
            ylabel=unit,
        )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.grid(axis="y", color="#e0e6e8")
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
        ax.tick_params(length=0)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.73, bottom=0.20, wspace=0.40)
    fig.suptitle("Qwen3.5-0.8B on Apple M4", x=0.045, y=0.98, ha="left", weight="bold", fontsize=18)
    fig.text(
        0.045,
        0.85,
        "Q4_K_M  ·  128 and 1,024 input tokens  ·  64 output tokens per request  ·  "
        + meta["device"],
        fontsize=11,
    )
    fig.text(
        0.045,
        0.04,
        f"Each line joins one pair of fresh servers. Heavy marks show medians. Disk-backed weight pages can remain resident.",
        fontsize=9,
    )
    fig.savefig(args.trial / ("confirmation.png" if args.confirmation else "comparison.png"), dpi=165)
    plt.close(fig)
    summary = {}
    for label, _, metric in scales:
        summary[label] = {
            key: median(metric(p[j]) for p in pairs)
            for j, key in enumerate(("incumbent", "candidate"))
        }
    summary["phases"] = {}
    for n in meta["input_lengths"]:
        summary["phases"][n] = {
            key: {
                phase: median(
                    next(t for t in pair[j]["runs"] if t["prompt"] == n)[phase] for pair in pairs
                )
                for phase in ("pp", "tg")
            }
            for j, key in enumerate(("incumbent", "candidate"))
        }
    summary["ready_s"] = {
        key: median(pair[j]["ready_s"] for pair in pairs)
        for j, key in enumerate(("incumbent", "candidate"))
    }
    print(json.dumps({"summary": summary, "decision": decision}, indent=2))


if __name__ == "__main__":
    main()
