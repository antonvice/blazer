"""Summarize paired trials and draw the fresh-prefill release figures."""

import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from fresh_prefill import BASE, DEST
from research import save

BLUE, GREEN, ORANGE, GREY = "#245179", "#087e78", "#b55431", "#697783"
COMPACT = "fresh-128"


def read(path):
    return json.loads(path.read_text())


def paired(blocks, baseline, candidate):
    pairs = [(r[baseline], r[candidate]) for r in blocks]
    times = [a["total_s"] / b["total_s"] for a, b in pairs]
    peaks = [1 - b["peak_physical_bytes"] / a["peak_physical_bytes"] for a, b in pairs]
    return {
        "pairs": len(pairs),
        "wins": sum(x > 1 for x in times),
        "speedup": median(times),
        "range": [min(times), max(times)],
        "peak_reduction": median(peaks),
        "first_token_speedup": median(a["ttft_s"] / b["ttft_s"] for a, b in pairs),
        "same_ids": sum(a["ids"] == b["ids"] for a, b in pairs),
    }


def data(paths, arms):
    blocks = []
    for path in paths:
        raw = read(path)
        block = {(r["build"], r["mode"]): r for r in raw}
        if (
            set(block) != set(arms)
            or len(raw) != len(arms)
            or len({r["input_sha256"] for r in raw}) != 1
        ):
            raise ValueError(f"incomplete block: {path}")
        if any(r["timings"]["cache_n"] or len(r["ids"]) != 32 for r in raw):
            raise ValueError("wrong workload")
        blocks.append(block)
    if not blocks:
        raise ValueError("missing measurements")
    return blocks


def stats(rows):
    return {
        "ttft_s": median(r["ttft_s"] for r in rows),
        "total_s": median(r["total_s"] for r in rows),
        "prompt_tps": median(r["timings"]["prompt_per_second"] for r in rows),
        "decode_tps": median(r["timings"]["predicted_per_second"] for r in rows),
        "peak_mib": median(r["peak_physical_bytes"] / 2**20 for r in rows),
        "rss_mib": median(r["rss_bytes"] / 2**20 for r in rows),
    }


def setup(ax, title, ylabel):
    ax.set_title(title, loc="left", weight="bold", fontsize=12)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", color="#e1e5e8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)


def draw(folder):
    arms = [(b, m) for b in ("project", "reference") for m in (BASE, COMPACT)]
    report = {}
    manifest = read(folder / "environment.json")
    dispatch = {
        "machine": manifest["machine"],
        "threads": 4,
        "binaries": manifest["project"],
        "prompt_batch_size": 128,
        "context_checkpoints": 0,
        "measurement": "Fresh, uncached Metal HTTP requests. Median complete latency and peak process footprint.",
        "workloads": [],
    }
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.9), layout="constrained")
    fig.suptitle("Fresh Qwen3.5-4B requests on Apple M4", weight="bold", fontsize=17)
    for col, (n, stage, count) in enumerate(
        [(992, "confirm", 4), (4064, "holdout", 2)]
    ):
        blocks = data(sorted(folder.glob(f"{stage}-{COMPACT}-{n}-*.json")), arms)
        if len(blocks) != count:
            raise ValueError(f"expected {count} blocks")
        row = {
            "medians": {f"{b}/{m}": stats([r[(b, m)] for r in blocks]) for b, m in arms}
        }
        for build in ("project", "reference"):
            row[build] = paired(blocks, (build, BASE), (build, COMPACT))
        row["compact_vs_matched_reference"] = paired(
            blocks, ("reference", COMPACT), ("project", COMPACT)
        )
        report[str(n)] = row
        # Publish only shapes whose every continuation matched both matched reference arms.
        if any(len({tuple(r["ids"]) for r in block.values()}) != 1 for block in blocks):
            raise ValueError("cannot publish a shape with differing greedy outputs")
        m = row["medians"]["project/" + COMPACT]
        first = [block[("project", COMPACT)]["ttft_s"] for block in blocks]
        dispatch["workloads"].append(
            {
                "device": "MTL0",
                "sha256": manifest["model"],
                "shape": [n + 32, n, 32],
                "seconds": m["total_s"],
                "ttft_s": m["ttft_s"],
                "decode_tps": m["decode_tps"],
                "peak_physical_mib": m["peak_mib"],
                "observations": count,
                "ttft_range_s": [min(first), max(first)],
            }
        )
        for ax, metric, label, scale in (
            (axes[0, col], "total_s", "Complete request (s)", 1),
            (
                axes[1, col],
                "peak_physical_bytes",
                "Peak physical footprint (MiB)",
                2**20,
            ),
        ):
            setup(ax, f"{n:,} input + 32 output  ·  {count} pairs", label)
            for k, (build, color) in enumerate(
                (("project", BLUE), ("reference", GREEN))
            ):
                for block in blocks:
                    x = [k * 2.5, k * 2.5 + 1]
                    y = [block[(build, m)][metric] / scale for m in (BASE, COMPACT)]
                    ax.plot(x, y, "o-", color=color, alpha=0.45, lw=1.3, ms=4)
                y = [
                    median(b[(build, m)][metric] / scale for b in blocks)
                    for m in (BASE, COMPACT)
                ]
                ax.plot(x, y, "D-", color=color, lw=2.5, ms=6, label=build)
            ax.set_xticks(
                [0, 1, 2.5, 3.5],
                ["Project\n512", "Project\n128", "Pristine\n512", "Pristine\n128"],
                fontsize=9,
            )
            ax.set_xlim(-0.35, 3.85)
    fig.savefig(folder / "fresh-requests.png", dpi=170)
    plt.close(fig)
    pilot = {r["mode"]: r for r in read(folder / "screen-992-0.json")}
    modes = [BASE, "fresh-128", "fresh-256", "fresh-512", "fresh-1024"]
    fig, ax = plt.subplots(figsize=(8.4, 4.1), layout="constrained")
    setup(
        ax,
        "992 fresh tokens on the release engine · one screening run per setting",
        "Client time (s)",
    )
    x = list(range(len(modes)))
    first = [pilot[m]["ttft_s"] for m in modes]
    ax.bar(x, first, color=BLUE, label="Time to first token")
    ax.bar(
        x,
        [pilot[m]["total_s"] - t for m, t in zip(modes, first)],
        bottom=first,
        color="#99cfc4",
        label="Rest of stream",
    )
    ax.set_xticks(
        x,
        [
            "512\ncheckpoints",
            "128\nno checkpoints",
            "256\nno checkpoints",
            "512\nno checkpoints",
            "1024\nno checkpoints",
        ],
        fontsize=9,
    )
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncols=2)
    fig.savefig(folder / "batch-screen.png", dpi=170)
    plt.close(fig)
    save(folder / "dispatch.json", dispatch)
    save(folder / "summary.json", report)
    return report


def kernels(folder):
    keys = [(b, BASE) for b in ("project", "eight-group", "reference")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    fig.suptitle(
        "From one recurrent layer to a full 4B request", weight="bold", fontsize=16
    )
    ax = axes[0]
    setup(ax, "Isolated Metal operator", "Speedup vs release (×)")
    op_stats = {}
    for variant, source, color, shift, label in (
        ("eight-group", "gdn-groups", GREEN, -0.16, "8 groups · exact"),
        ("two-row", "gdn-prefill", ORANGE, 0.16, "2 rows · numerical drift"),
    ):
        op = read(folder / f"{source}-operator.json")
        op_stats[variant] = {}
        for x, n in enumerate((1, 31, 32, 128, 512)):
            matches = [r["runs"] for r in op if r["input"] == n]
            if len(matches) != 4:
                raise ValueError("incomplete operator trial")
            ratios = [
                median(a["project"]["ms"]) / median(a[variant]["ms"]) for a in matches
            ]
            ax.scatter(
                [x + shift + j for j in (-0.06, -0.02, 0.02, 0.06)],
                ratios,
                s=18,
                color=color,
                alpha=0.43,
            )
            ax.scatter(
                x + shift,
                median(ratios),
                s=35,
                marker="D",
                color=color,
                label=label if x == 0 else None,
            )
            op_stats[variant][str(n)] = {
                "median_speedup": median(ratios),
                "range": [min(ratios), max(ratios)],
            }
    ax.set_yscale("log", base=2)
    ax.set_yticks([0.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    ax.legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.16),
        ncols=2,
        fontsize=8,
    )
    ax.axhline(1, color=GREY, ls="--", lw=1)
    ax.set_xticks(range(5), ["1", "31", "32", "128", "512"])
    ax.set_xlabel("Tokens in one Gated DeltaNet call")
    summary = {}
    manifest = read(folder / "environment.json")
    routes = {k: manifest[k] for k in ("machine", "model")}
    routes.update(
        threads=4,
        binaries=manifest["project"],
        metal_sha256=read(folder / "kernel-environment.json")["metal_sha256"],
        workloads=[],
    )
    for ax, n, pattern in (
        (axes[1], 992, "kernel-992-*.json"),
        (axes[2], 4064, "kernel-holdout-4064-*.json"),
    ):
        blocks = data(sorted(folder.glob(pattern)), keys)
        if len(blocks) != 6 or len({tuple(b) for b in blocks}) != 6:
            raise ValueError(f"expected all six execution orders at {n} inputs")
        if any(len({tuple(r["ids"]) for r in b.values()}) != 1 for b in blocks):
            raise ValueError("whole-request kernel continuations differ")
        section = {
            "medians": {b: stats([r[(b, BASE)] for r in blocks]) for b, _ in keys},
            "vs_project": paired(blocks, keys[0], keys[1]),
            "vs_pristine": paired(blocks, keys[2], keys[1]),
        }
        latency_ratios = [b[keys[1]]["total_s"] / b[keys[0]]["total_s"] for b in blocks]
        if sum(r < 1 for r in latency_ratios) >= 5 and median(latency_ratios) <= 0.97:
            routes["workloads"].append(
                {
                    "shape": [n + 32, n, 32],
                    "simd_groups": 8,
                    "observations": len(blocks),
                    "complete_request_s": section["medians"]["eight-group"]["total_s"],
                    "first_token_s": section["medians"]["eight-group"]["ttft_s"],
                    "wins_over_release": section["vs_project"]["wins"],
                    "speedup_over_release": section["vs_project"]["speedup"],
                    "wins_over_pristine": section["vs_pristine"]["wins"],
                    "speedup_over_pristine": section["vs_pristine"]["speedup"],
                }
            )
        if n == 992:
            summary.update(section)
        else:
            section["first_two_vs_project"] = paired(blocks[:2], keys[0], keys[1])
            section["additional_four_vs_project"] = paired(blocks[2:], keys[0], keys[1])
            section["additional_four_vs_pristine"] = paired(
                blocks[2:], keys[2], keys[1]
            )
            summary["holdout_4064"] = section
        setup(ax, f"{n:,} inputs + 32 outputs", "Complete request (s)")
        for block in blocks:
            ax.plot(
                range(3),
                [block[k]["total_s"] for k in keys],
                "o-",
                color=GREY,
                alpha=0.42,
                lw=1.2,
                ms=4,
            )
        ax.plot(
            range(3),
            [section["medians"][b]["total_s"] for b, _ in keys],
            "D-",
            color=BLUE,
            lw=2.5,
            ms=6,
        )
        ax.set_xticks(range(3), ["Release", "8 SIMD groups", "Pristine"])
        ax.set_xlim(-0.3, 2.3)
    summary["operator"] = op_stats
    fig.savefig(folder / "kernel-to-request.png", dpi=170)
    plt.close(fig)
    save(folder / "kernel-summary.json", summary)
    save(folder / "kernel-dispatch.json", routes)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=DEST)
    p.add_argument("--kernel", action="store_true")
    a = p.parse_args()
    draw(a.output)
    if a.kernel:
        kernels(a.output)
