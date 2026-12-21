"""Paired batch-one workload, measuring the real server's time and physical memory on macOS."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time

from context import PASSAGE, CACHE, ROOT, command, request, session

QUANTS = ("Q4_K_M", "Q8_0", "Q4_0")
DEST = ROOT / "results/efficiency"
SAMPLE_TEXT = (
    PASSAGE
    + " The quick brown fox 🦊 jumped. Привет! 漢字 test.\n"
    + "def f(x):\n    return x * 17\n"
)


def sample(engine, device, quant, lengths, outputs, cache=None, binary_dir=None):
    model = CACHE / f"models/Qwen3.5-0.8B-{quant}.gguf"
    config = dict(
        model=str(model),
        device=device,
        context=max(lengths) + outputs + 32,
        threads=4,
        mtp_active=False,
        projector=None,
        flash_attention="on",
    )
    cmd = command(config)
    env = dict(os.environ, LAB_VARIANT=engine, LAB_PACKED_Q4="0")
    env.pop("LAB_REPACK_CACHE", None)
    if engine != "stock" and cache is not None:
        cache.mkdir(mode=0o700, parents=True, exist_ok=True)
        env["LAB_REPACK_CACHE"] = str(cache)
    libdir = binary_dir or (CACHE / "stock-bin" if engine == "stock" else CACHE / "build/bin")
    cmd[0] = str(libdir / "llama-server")
    env["DYLD_LIBRARY_PATH"] = str(libdir)
    tick = time.perf_counter()
    with session(cmd, env) as path:
        load_s = time.perf_counter() - tick
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as peer:
            peer.connect(str(path))
            # SOL_LOCAL / LOCAL_PEERPID in the Darwin SDK.
            pid = peer.getsockopt(0, 2)

        def memory():
            return list(
                map(
                    int,
                    subprocess.check_output([CACHE / "obj/footprint", str(pid)], text=True).split(),
                )
            )

        initial = memory()
        ids = request(path, "/tokenize", {"content": SAMPLE_TEXT, "add_special": False})["tokens"]

        def generate(n, count):
            prompt = (ids * (n // len(ids) + 1))[:n]
            started = time.perf_counter()
            r = request(
                path,
                "/completion",
                dict(
                    prompt=prompt,
                    n_predict=count,
                    temperature=0,
                    cache_prompt=False,
                    ignore_eos=True,
                    return_tokens=True,
                ),
            )
            t = r["timings"]
            assert (t["prompt_n"], t["predicted_n"], len(r["tokens"])) == (n, count, count), t
            return dict(
                seconds=time.perf_counter() - started,
                pp=t["prompt_per_second"],
                tg=t["predicted_per_second"],
                token_hash=hashlib.sha256(json.dumps(r["tokens"]).encode()).hexdigest(),
            )

        generate(32, 4)
        measures = []
        for n in lengths:
            measures.append(dict(prompt=n, output=outputs, **generate(n, outputs)))
        current, peak, rss = memory()
        return dict(
            engine=engine,
            device=device,
            quant=quant,
            ready_s=load_s,
            idle_physical=initial[0],
            peak_physical=peak,
            physical=current,
            rss=rss,
            input_hash=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            runs=measures,
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quant", choices=QUANTS, default="Q4_K_M")
    ap.add_argument("--device", choices=("cpu", "MTL0"), default="cpu")
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--prompts", type=int, nargs="+", default=[128, 1024])
    ap.add_argument("--output", type=int, default=64)
    ap.add_argument("--name", default=None)
    ap.add_argument(
        "--weight-cache", action="store_true", help="map verified, repacked CPU weight files"
    )
    args = ap.parse_args()
    DEST.mkdir(exist_ok=True)
    path = DEST / (args.name or f"{args.quant}-{args.device}.json")
    rows = []
    for pair in range(args.pairs):
        for engine in ("stock", "mojo") if pair % 2 == 0 else ("mojo", "stock"):
            lengths = args.prompts if pair % 2 == 0 else args.prompts[::-1]
            r = sample(
                engine,
                args.device,
                args.quant,
                lengths,
                args.output,
                CACHE / "packed-weights" if args.weight_cache else None,
            )
            rows.append(dict(pair=pair, weight_cache=args.weight_cache and engine != "stock", **r))
            print(
                pair,
                engine,
                round(r["ready_s"], 2),
                round(r["peak_physical"] / 2**20, 1),
                [(x["prompt"], round(x["pp"]), round(x["tg"], 1)) for x in r["runs"]],
                flush=True,
            )
        assert rows[-1]["input_hash"] == rows[-2]["input_hash"]
        assert {x["prompt"]: x["token_hash"] for x in rows[-1]["runs"]} == {
            x["prompt"]: x["token_hash"] for x in rows[-2]["runs"]
        }
        path.with_suffix(".tmp").write_text(json.dumps(rows, indent=2) + "\n")
    path.with_suffix(".tmp").replace(path)


if __name__ == "__main__":
    main()
