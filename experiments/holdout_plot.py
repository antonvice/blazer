"""Plot the independent CPU throughput and process-memory measurements."""

import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "results/research/q6-head"
warm = json.loads((TRIAL / "warm-decode.json").read_text())
holdout = json.loads((TRIAL / "holdout.json").read_text())
assert len(warm) == 12 and len(holdout) == 6
names = ("llama.cpp", "mapped-repack", "q6-head")
labels = ("llama.cpp", "Accepted build", "Q6 challenger")
colors = ("#566472", "#007f72", "#b06e30")
fig, (speed, mem) = plt.subplots(
    1, 2, figsize=(11.5, 4.8), gridspec_kw={"width_ratios": [1.12, 1]}
)
for row in warm:
    speed.plot(
        range(3), [row["results"][n]["tg"] for n in names], color="#c3ccd0", lw=0.9
    )
for j, name in enumerate(names):
    values = [r["results"][name]["tg"] for r in warm]
    speed.scatter([j] * len(warm), values, s=20, color=colors[j], alpha=0.78, zorder=3)
    m = median(values)
    speed.hlines(m, j - 0.17, j + 0.17, color=colors[j], lw=3, zorder=4)
    speed.text(
        j,
        max(max(r["results"][n]["tg"] for n in names) for r in warm) + 2,
        f"{m:.1f}",
        ha="center",
        weight="bold",
        color=colors[j],
    )
speed.margins(y=0.17)
speed.set(
    xticks=range(3),
    xticklabels=labels,
    ylabel="Decode tokens/s",
    title="Warm generation · 12 matched rounds",
)
groups = ("peak_physical", "rss")
for j, name in enumerate(names):
    values = [median(r[name][k] for r in holdout) / 2**20 for k in groups]
    bars = mem.bar(
        [i + 0.22 * (j - 1) for i in range(2)],
        values,
        width=0.21,
        color=colors[j],
        label=labels[j],
        zorder=3,
    )
    mem.bar_label(bars, labels=[f"{v:,.0f}" for v in values], padding=3, fontsize=9)
mem.set(
    xticks=[0, 1],
    xticklabels=["Peak physical footprint", "Resident after requests"],
    ylabel="MiB",
    title="Process memory · 6 fresh-server rounds",
)
mem.set_ylim(0, 1300)
fig.legend(
    *mem.get_legend_handles_labels(),
    loc="lower center",
    ncol=3,
    frameon=False,
    bbox_to_anchor=(0.52, 0.005),
)
for ax in (speed, mem):
    ax.grid(axis="y", color="#e0e6e8", lw=0.75)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=5)
    ax.title.set_fontsize(12)
fig.suptitle(
    "Qwen3.5-0.8B Q4_K_M on Apple M4 CPU", x=0.06, ha="left", weight="bold", fontsize=18
)
fig.text(
    0.06,
    0.86,
    "Four CPU threads. Each line joins identical 96-token continuations. Labels show medians.",
    fontsize=10,
)
fig.subplots_adjust(left=0.075, right=0.98, top=0.74, bottom=0.16, wspace=0.26)
fig.savefig(ROOT / "results/efficiency/holdout.png", dpi=165)
plt.close(fig)
