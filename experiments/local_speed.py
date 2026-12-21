"""Measure identical short text requests on the cached Mac models, using their public servers."""

import argparse
import tempfile
import time
from pathlib import Path
from statistics import median

from mac_sessions import post, send_chat, server
from research import save

PROMPT = (
    "Write a short field guide to an oak tree. Describe its leaves, bark and seeds.\n"
)
CHECKS = (
    ("arithmetic", "What is 17 + 25? Reply with the number only.", "42"),
    (
        "extraction",
        "Receipt: 7 items, order code PINE-417, total $58. Return only the order code.",
        "PINE-417",
    ),
    (
        "routing",
        "Choose exactly one label: billing or shipping. My parcel never arrived. Return only the label.",
        "shipping",
    ),
)


def measure(model, device, work):
    with server(work, device, model=model, tokens=32) as port:
        request = {
            "prompt": PROMPT,
            "temperature": 0,
            "ignore_eos": True,
            "cache_prompt": False,
            "return_tokens": True,
            "n_predict": 32,
        }
        # Warm on a distinct input so loading and graph initialization precede timing.
        status, _ = post(
            port, "/completion", {**request, "prompt": "Warm up.", "n_predict": 4}
        )
        assert status == 200
        samples = []
        for _ in range(3):
            start = time.perf_counter()
            status, reply = post(port, "/completion", request)
            elapsed = time.perf_counter() - start
            if status != 200 or len(reply.get("tokens", [])) != 32:
                raise RuntimeError(
                    f"{model}/{device}: incomplete 32-token response: {reply}"
                )
            t = reply["timings"]
            samples.append(
                {
                    "elapsed_s": elapsed,
                    "prompt_n": t["prompt_n"],
                    "prompt_ms": t["prompt_ms"],
                    "decode_tps": t["predicted_per_second"],
                    "ids": reply["tokens"],
                }
            )
        if not all(
            s["prompt_n"] == samples[0]["prompt_n"] > 1
            and s["ids"] == samples[0]["ids"]
            for s in samples
        ):
            raise RuntimeError(
                f"{model}/{device}: repeated greedy requests differed or reused a prompt"
            )
        checks = {}
        for name, question, expected in CHECKS:
            answer = send_chat(port, [{"role": "user", "content": question}])
            checks[name] = {
                "answer": answer,
                "expected": expected,
                "exact": answer.casefold() == expected.casefold(),
            }
    return {
        "model": model,
        "device": device,
        "samples": samples,
        "checks": checks,
    }


def plot(trials, output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(row["model"] for row in trials))
    samples = {(r["model"], r["device"]): r["samples"] for r in trials}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, metric, title in zip(
        axes,
        ("elapsed_s", "decode_tps"),
        ("Complete request (seconds)", "Decode (tokens/s)"),
    ):
        for offset, device, label, color in (
            (-0.18, "cpu", "CPU", "#425b79"),
            (0.18, "MTL0", "Metal", "#278077"),
        ):
            values = [median(s[metric] for s in samples[m, device]) for m in models]
            bars = ax.barh(
                [i + offset for i in range(len(models))],
                values,
                0.34,
                color=color,
                label=label,
            )
            ax.bar_label(
                bars, fmt="%.1f" if metric == "decode_tps" else "%.2f", padding=3
            )
        ax.set_yticks(range(len(models)), [m.split("/")[-1] for m in models])
        ax.invert_yaxis()
        ax.set_xlabel(title)
        ax.margins(x=0.22)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(loc="best")
    fig.suptitle("Apple M4 · same short prompt · 32 output tokens · median of three")
    fig.savefig(output, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", nargs="+", help="pinned model aliases or local GGUF paths"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = {"prompt": PROMPT, "output_tokens": 32, "context": 1024, "trials": []}
    with tempfile.TemporaryDirectory() as tmp:
        for i, model in enumerate(args.models):
            for device in ("cpu", "MTL0") if i % 2 == 0 else ("MTL0", "cpu"):
                row = measure(model, device, Path(tmp))
                result["trials"].append(row)
                print(model, device, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save(args.output, result)
    plot(result["trials"], args.output.with_suffix(".png"))


if __name__ == "__main__":
    main()
