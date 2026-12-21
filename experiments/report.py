"""Generate the M4 benchmark figures and summary statistics from the saved samples."""

import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

DEST = Path(__file__).resolve().parents[1] / "results/inference"
COLORS = {"stock": "#65768a", "mojo": "#00796e", "mojo-packed": "#ab5400", "mlx": "#7450a4"}
LABELS = {
    "stock": "llama.cpp",
    "mojo": "Mojo engine",
    "mojo-packed": "Mojo + packed CPU matvecs",
    "mlx": "MLX LM",
}
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.labelcolor": "#394758",
        "text.color": "#152330",
        "xtick.color": "#394758",
        "ytick.color": "#394758",
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
    }
)


def base_axes(ax):
    ax.grid(axis="x", color="#dce2e6", linewidth=0.7)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))


def throughput():
    samples = defaultdict(lambda: defaultdict(list))
    rss = defaultdict(list)
    with (DEST / "throughput.csv").open() as stream:
        for r in csv.DictReader(stream):
            key = (r["quant"], r["device"], r["engine"], r["phase"])
            samples[key][int(r["round"])].append(float(r["tok_s"]))
            rss[key].append(int(r["peak_rss_bytes"]))
    rows = []
    for key, rounds in samples.items():
        if sorted(rounds) != list(range(4)) or any(len(r) != 2 for r in rounds.values()):
            raise ValueError(key)
        quant, device, engine, phase = key
        values = [median(rounds[i]) for i in range(4)]
        ref = samples[quant, device, "stock", phase]
        changes = [100 * (v / median(ref[i]) - 1) for i, v in enumerate(values)]
        rows.append(
            {
                "quant": quant,
                "device": device,
                "engine": engine,
                "phase": phase,
                "median": median(values),
                "rounds": values,
                "paired_pct": median(changes),
                "paired_min": min(changes),
                "paired_max": max(changes),
                "wins": sum(x > 0 for x in changes),
                "peak_rss_mib": median(rss[key]) / 2**20,
            }
        )
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6))
    for col, phase in enumerate(["prefill", "decode"]):
        for i, device in enumerate(["cpu", "metal"]):
            ax = axes[i, col]
            engines = ["stock", "mojo", "mojo-packed"] if device == "cpu" else ["stock", "mojo"]
            for j, quant in enumerate(["Q4_K_M", "Q4_0", "Q8_0"]):
                for k, engine in enumerate(engines):
                    r = next(
                        v
                        for v in rows
                        if (v["quant"], v["device"], v["engine"], v["phase"])
                        == (quant, device, engine, phase)
                    )
                    y = 2 - j + (len(engines) / 2 - 0.5 - k) * 0.21
                    ax.hlines(
                        y, min(r["rounds"]), max(r["rounds"]), color=COLORS[engine], alpha=0.7
                    )
                    ax.scatter(r["rounds"], [y] * 4, color=COLORS[engine], s=13, alpha=0.55)
                    ax.scatter(
                        r["median"],
                        y,
                        color=COLORS[engine],
                        s=44,
                        zorder=3,
                        edgecolor="white",
                        linewidth=0.6,
                    )
            ax.set(
                title=f"{'CPU' if i == 0 else 'Metal'}  ·  {'Prompt processing' if col == 0 else 'Decode'}",
                yticks=[0, 1, 2],
                yticklabels=["Q8_0", "Q4_0", "Q4_K_M"],
                ylim=(-0.5, 2.5),
                xlabel="tokens / second",
            )
            ax.set_xlim(left=0)
            base_axes(ax)
    fig.subplots_adjust(top=0.78, bottom=0.13, left=0.10, right=0.98, hspace=0.67, wspace=0.29)
    fig.suptitle(
        "Qwen3.5-0.8B throughput on Apple M4",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.055,
        0.91,
        "128 prompt or generated tokens  ·  one sequence  ·  four CPU threads  ·  flash attention on",
        fontsize=11,
    )
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=COLORS[k], label=LABELS[k])
        for k in ("stock", "mojo", "mojo-packed")
    ]
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.045, 0.887), frameon=False, ncol=3
    )
    fig.text(
        0.055,
        0.028,
        "Four processes per configuration. Small dots show process medians, large dots show the median across processes.",
        fontsize=9,
    )
    fig.savefig(DEST / "throughput.png", dpi=165)
    plt.close(fig)
    return rows


def speculative():
    with (DEST / "speculative.json").open() as f:
        data = json.load(f)
    groups = defaultdict(list)
    for r in data:
        groups[r["device"], r["prompt"], r["engine"], r["mtp"]].append(r)
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.7))
    for ax, device in zip(axes, ["cpu", "MTL0"]):
        for j, prompt in enumerate(["prose", "code"]):
            for k, (engine, mtp) in enumerate(
                [("stock", False), ("stock", True), ("mojo", False), ("mojo", True)]
            ):
                trials = groups[device, prompt, engine, mtp]
                if len(trials) != 3:
                    raise ValueError("incomplete speculative results")
                speeds = [r["tg"] for r in trials]
                controls = groups[device, prompt, "stock", False]
                same = all(r["ids"] == ref["ids"] for r, ref in zip(trials, controls))
                accepted = sum(r["accepted"] for r in trials)
                draft = sum(r["draft"] for r in trials)
                rows.append(
                    {
                        "device": device,
                        "prompt": prompt,
                        "engine": engine,
                        "mtp": mtp,
                        "tg": median(speeds),
                        "min": min(speeds),
                        "max": max(speeds),
                        "accepted_pct": 100 * accepted / draft if draft else None,
                        "greedy_parity": same,
                    }
                )
                y = 1 - j + (0.5 * 3 - k) * 0.16
                color = COLORS[engine]
                ax.hlines(y, min(speeds), max(speeds), color=color)
                ax.scatter(
                    median(speeds),
                    y,
                    marker="D" if mtp else "o",
                    s=54,
                    edgecolor=color,
                    facecolor=color if mtp else "white",
                    zorder=3,
                )
        ax.set(
            title="CPU" if device == "cpu" else "Metal",
            yticks=[0, 1],
            yticklabels=["Code", "Prose"],
            ylim=(-0.5, 1.5),
            xlabel="generated tokens / second",
        )
        base_axes(ax)
    upper = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        ax.set_xlim(0, upper)
    fig.subplots_adjust(left=0.09, right=0.98, top=0.69, bottom=0.20, wspace=0.25)
    fig.suptitle(
        "When does multi-token prediction help?",
        x=0.05,
        y=0.98,
        ha="left",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.05,
        0.87,
        "Qwen3.5-0.8B Q4_K_M  ·  128 generated tokens  ·  median and range of three requests",
        fontsize=10,
    )
    handles = [
        Line2D([], [], color=COLORS[k], marker="o", linestyle="none", label=LABELS[k])
        for k in ("stock", "mojo")
    ]
    handles.extend(
        [
            Line2D([], [], color="#354653", marker=m, markerfacecolor=c, linestyle="none", label=l)
            for m, c, l in [("o", "white", "Standard"), ("D", "#354653", "MTP")]
        ]
    )
    fig.legend(
        handles=handles, bbox_to_anchor=(0.04, 0.84), loc="upper left", frameon=False, ncol=4
    )
    parity = {
        d: sum(
            r["greedy_parity"]
            for r in rows
            if r["device"] == d and r["engine"] == "mojo" and r["mtp"]
        )
        for d in ("cpu", "MTL0")
    }
    fig.text(
        0.05,
        0.045,
        f"Greedy continuations preserved with MTP on our build: {parity['cpu']}/2 on CPU and {parity['MTL0']}/2 on Metal.",
        fontsize=9,
    )
    fig.savefig(DEST / "speculative.png", dpi=165)
    plt.close(fig)
    return rows


def context():
    data = json.loads((DEST / "context.json").read_text())
    rows = []
    fig, axes = plt.subplots(1, 2, figsize=(10.7, 4.6))
    lengths = (128, 1024, 4096)
    for ax, phase, label in zip(axes, ("pp", "tg"), ("Prompt processing", "Decode")):
        for eng in ("stock", "mojo", "mlx"):
            medians, lower, upper = [], [], []
            for length in lengths:
                values = [r[phase] for r in data if r["engine"] == eng and r["prompt"] == length]
                if len(values) != 3:
                    raise ValueError("incomplete context benchmark")
                medians.append(median(values))
                lower.append(medians[-1] - min(values))
                upper.append(max(values) - medians[-1])
                rows.append(
                    {
                        "engine": eng,
                        "prompt": length,
                        "phase": phase,
                        "median": median(values),
                        "min": min(values),
                        "max": max(values),
                    }
                )
            ax.errorbar(
                lengths,
                medians,
                yerr=(lower, upper),
                fmt="o-",
                color=COLORS[eng],
                label=LABELS[eng],
                linewidth=1.7,
                elinewidth=1,
                capsize=3,
            )
        ax.set_xscale("log", base=2)
        ax.set(
            xticks=lengths,
            xticklabels=["128", "1,024", "4,096"],
            xlabel="input tokens",
            ylabel="tokens / second",
            title=label,
            ylim=(0, None),
        )
        ax.grid(axis="y", color="#dce2e6")
        ax.tick_params(length=0)
    fig.subplots_adjust(left=0.09, right=0.985, top=0.68, bottom=0.18, wspace=0.29)
    fig.suptitle(
        "The same prompt tokens across three local engines",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.055,
        0.87,
        "Metal on Apple M4  ·  128 generated tokens  ·  median and range of three requests per engine and length",
        fontsize=10,
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.045, 0.83),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.055,
        0.035,
        "llama.cpp and Mojo use the same Q4_K_M GGUF. MLX uses affine 4-bit weights with a group size of 64.",
        fontsize=9,
    )
    fig.savefig(DEST / "context.png", dpi=165)
    plt.close(fig)
    return rows


def operators():
    pairs = defaultdict(lambda: defaultdict(dict))
    with (DEST / "operators.csv").open() as f:
        for row in csv.DictReader(f):
            key = row["format"], int(row["rows"]), int(row["columns"])
            pairs[key][int(row["round"])][row["engine"]] = float(row["microseconds"])
    rows = []
    for (fmt, n, k), rounds in pairs.items():
        if len(rounds) != 9:
            raise ValueError("missing operator pair")
        changes = [100 * (r["mojo"] / r["stock"] - 1) for r in rounds.values()]
        rows.append(
            {
                "format": fmt,
                "rows": n,
                "columns": k,
                "paired_change": median(changes),
                "min": min(changes),
                "max": max(changes),
            }
        )
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.7), sharey=True)
    formats = ["Q4_0", "Q4_K", "Q5_K", "Q6_K", "Q8_0"]
    for ax, (n, k) in zip(axes, [(3584, 1024), (1024, 3584), (248320, 1024)]):
        selected = [r for r in rows if r["rows"] == n and r["columns"] == k]
        for r in selected:
            value = r["paired_change"]
            y = formats.index(r["format"])
            color = COLORS["mojo"] if value < 0 else COLORS["mojo-packed"]
            ax.hlines(y, 0, value, color=color, linewidth=2)
            ax.scatter(value, y, color=color, s=35, zorder=3)
            ax.annotate(
                f"{value:+.1f}%",
                (value, y),
                xytext=(5 if value >= 0 else -5, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=9,
            )
        ax.axvline(0, color="#888f97", lw=0.9)
        ax.set(
            yticks=list(range(len(formats))),
            yticklabels=formats,
            title=f"{n:,} × {k:,}",
            xlabel="latency change (%)",
            ylim=(4.6, -0.6),
        )
        base_axes(ax)
    lo = min(r["paired_change"] for r in rows)
    hi = max(r["paired_change"] for r in rows)
    delta = max(hi - lo, 5) * 0.23
    for ax in axes:
        ax.set_xlim(min(0, lo) - delta, max(0, hi) + delta)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.72, bottom=0.21, wspace=0.23)
    fig.suptitle(
        "Packed Mojo matvecs against the pinned ARM kernels",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.055,
        0.86,
        "One CPU thread  ·  nine paired rounds per shape  ·  negative values favor Mojo",
        fontsize=11,
    )
    fig.text(
        0.055,
        0.045,
        "Dimensions are output rows × input columns. The vocabulary projection was tested in the three indicated formats.",
        fontsize=9,
    )
    fig.savefig(DEST / "operators.png", dpi=165)
    plt.close(fig)
    return rows


if __name__ == "__main__":
    results = {
        "throughput": throughput(),
        "speculative": speculative(),
        "context": context(),
        "operators": operators(),
    }
    (DEST / "statistics.json").write_text(json.dumps(results, indent=2) + "\n")
