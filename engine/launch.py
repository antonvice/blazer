#!/usr/bin/env python3
"""Load a local GGUF or pinned Hub artifact and run a batch-one local session."""

import argparse
import base64
import contextlib
import fcntl
import hashlib
import http.client
import json
import mimetypes
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from itertools import product
from pathlib import Path

from workload import release_choice

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / ".cache"
DEFAULT = "Qwen/Qwen3.5-0.8B"
PROFILE = CACHE / "calibration"
SERVER = CACHE / "build/bin/llama-server"


def preferred_gguf(files):
    # Draft-only files can share the target's quant suffix. An integrated MTP
    # checkpoint still qualifies; only skip a separate MTP folder or filename.
    candidates = [
        f
        for f in files
        if f.lower().endswith(".gguf")
        and "mmproj" not in f.lower()
        and not re.search(r"(?:^|/)mtp(?:[-_/]|\.gguf$)", f, re.IGNORECASE)
        and not re.search(r"-(?!00001)[0-9]{5}-of-[0-9]{5}\.gguf$", f, re.IGNORECASE)
    ]
    for suffix in ("q4_k_m", "q4_0"):
        matches = [
            f for f in candidates
            if re.search(rf"{suffix}(?:-00001-of-[0-9]{{5}})?\.gguf$", f, re.IGNORECASE)
        ]
        if matches:
            return matches[0] if len(matches) == 1 else None
    return candidates[0] if len(candidates) == 1 else None


def discover_quantization(base):
    relation = "base_model:quantized:" + base
    cmd = [
        "hf",
        "models",
        "ls",
        "--filter",
        "gguf",
        "--filter",
        relation,
        "--sort",
        "downloads",
        "--limit",
        "30",
        "--expand",
        "sha,siblings,tags",
        "--json",
    ]
    entries = json.loads(subprocess.check_output(cmd, text=True))
    # Prefer the original publisher. Keep Hub download order within each group.
    publisher = base.split("/")[0].casefold()
    for entry in sorted(entries, key=lambda e: e["id"].split("/")[0].casefold() != publisher):
        tags = {tag.casefold() for tag in entry.get("tags", [])}
        if relation.casefold() not in tags or "gguf" not in tags:
            continue
        files = [s["rfilename"] for s in entry["siblings"]]
        choice = preferred_gguf(files)
        if choice:
            print(
                f"Using the Hub-declared quantization {entry['id']}@{entry['sha']} / {choice}",
                file=sys.stderr,
            )
            return entry["id"], entry["sha"], files, choice
    raise ValueError(
        f"no unambiguous GGUF quantization found for {base}; pass a GGUF repository or file"
    )


def resolve(model, filename):
    path = Path(model).expanduser()
    if path.is_file():
        return path.absolute()
    if path.is_absolute() or model.startswith(".") or model.endswith(".gguf"):
        raise ValueError(f"missing local GGUF: {path}")
    repo, sep, revision = model.partition("@")
    # Short names of validated base repos resolve to their pinned GGUF derivative.
    known = json.loads((ROOT / "engine/models.json").read_text())["repositories"]
    entry = next(
        (
            r
            for r in known
            if (repo == r["base"] and not sep)
            or (repo == r["repo"] and (not sep or revision == r["revision"]))
        ),
        None,
    )
    if entry:
        repo, revision, files = entry["repo"], entry["revision"], list(entry["files"])
    else:
        if not shutil.which("hf"):
            raise ValueError("install huggingface_hub for the hf command")
        cmd = ["hf", "models", "info", repo, "--expand", "sha,siblings", "--json"]
        if sep:
            cmd += ["--revision", revision]
        info = json.loads(subprocess.check_output(cmd, text=True))
        revision = info["sha"]
        files = [f["rfilename"] for f in info["siblings"]]
        # A card normally identifies the base repo without specifying its revision.
        # Only consider external quantizations for an unpinned, implicit file request.
        if not sep and filename is None and not any(f.lower().endswith(".gguf") for f in files):
            repo, revision, files, filename = discover_quantization(info.get("id", repo))
    if filename is None:
        filename = preferred_gguf(files)
        if filename is None:
            raise ValueError("select a GGUF with --file or pass a compatible GGUF repository")
    if filename not in files or not filename.lower().endswith(".gguf"):
        raise ValueError("unknown GGUF file")
    if entry:
        local = CACHE / "models" / entry.get("local_names", {}).get(filename, filename)
        if local.is_file():
            return local.absolute()
    split = re.fullmatch(r"(.*)-([0-9]{5})-of-([0-9]{5})\.gguf", filename)
    needed = [filename]
    if split:
        prefix, _, count = split.groups()
        needed = [f"{prefix}-{i:05d}-of-{count}.gguf" for i in range(1, int(count) + 1)]
        if not needed or any(f not in files for f in needed):
            raise ValueError("incomplete GGUF shard set")
    if not shutil.which("hf"):
        raise ValueError("install huggingface_hub for the hf command")
    # hf retains snapshot-relative paths, which lets the backend locate each shard.
    cmd = ["hf", "download", repo, *needed, "--revision", revision, "--json"]
    snapshot = Path(json.loads(subprocess.check_output(cmd, text=True))["path"])
    path = snapshot if len(needed) == 1 else snapshot / needed[0]
    if not path.is_file():
        raise ValueError(f"downloaded GGUF not found at {path}")
    return path.absolute()


def inspect(shards):
    run = subprocess.run(
        [CACHE / "obj/inspect", *shards], capture_output=True, text=True, check=False
    )
    if run.returncode:
        raise ValueError(run.stderr[-1000:] or "invalid GGUF")
    return json.loads(run.stdout)


def model_shards(model):
    match = re.fullmatch(r"(.*)-([0-9]{5})-of-([0-9]{5})\.gguf", model.name)
    if not match:
        return [model]
    prefix, index, count = match.groups()
    if index != "00001":
        raise ValueError("launch the first GGUF shard")
    paths = [model.with_name(f"{prefix}-{n:05d}-of-{count}.gguf") for n in range(1, int(count) + 1)]
    if not paths or any(not p.is_file() for p in paths):
        raise ValueError("incomplete local GGUF shard set")
    return paths


def matching_projector(model):
    repos = json.loads((ROOT / "engine/models.json").read_text())["repositories"]
    with model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    for repo in repos:
        if digest in repo["files"].values() and "mmproj-F16.gguf" in repo["files"]:
            name = "mmproj-F16.gguf"
            projector = resolve(repo["repo"] + "@" + repo["revision"], name)
            with projector.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != repo["files"][name]:
                    raise ValueError(f"projector SHA-256 mismatch for {repo['base']}")
            return projector
    raise ValueError("pass the matching vision projector with --mmproj")


def runtime_env(plan, packed):
    env = {**os.environ, "LAB_VARIANT": "mojo", "LAB_PACKED_Q4": str(int(packed))}
    env.pop("LAB_REPACK_CACHE", None)
    if plan.get("metal_prefill") and plan["device"] == "MTL0":
        env["DYLD_LIBRARY_PATH"] = plan["metal_prefill"]["library_dir"]
    if plan["device"] == "cpu" and plan.get("cpu_weight_cache"):
        directory = Path(plan["cpu_weight_cache"])
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        env["LAB_REPACK_CACHE"] = str(directory)
    return env


def plan(args, model):
    shards = model_shards(model)
    meta = inspect(shards)
    if not meta["causal"] or meta["architecture"] in {"clip", "mtp", "t5encoder"}:
        raise ValueError(
            f"checkpoint is not a causal text generator: {meta['architecture']}"
        )
    if meta["architecture"] == "qwen35moe":
        moe = meta.get("moe", {})
        if not 0 < moe.get("per_token", 0) <= moe.get("experts", 0):
            raise ValueError("invalid Qwen3.5 MoE expert counts")
    meta["graph"] = {
        "qwen35": "Mojo Qwen3.5",
        "qwen35moe": "Mojo Qwen3.5 MoE with llama.cpp expert routing",
        "llama": "Llama decoder with shared Mojo SwiGLU, verified with SmolLM2",
    }.get(meta["architecture"], "upstream GGUF backend; unverified family")
    if not 0 < args.context <= meta["context_train"]:
        raise ValueError("context exceeds model limit or is zero")
    if (
        args.input_tokens is not None
        and not 0 < args.input_tokens <= args.context - args.tokens
    ):
        raise ValueError("input and requested output must fit within the context")
    if args.threads < 1:
        raise ValueError("threads must be positive")
    if args.mtp == "on" and not meta["mtp"]:
        raise ValueError("checkpoint has no supported MTP head")
    if args.mmproj == "auto" or (args.image and not args.mmproj):
        projector = matching_projector(model)
    else:
        projector = (
            Path(args.mmproj).expanduser().resolve(strict=True) if args.mmproj else None
        )
    if projector and meta["architecture"] != "qwen35":
        raise ValueError("vision currently tested for Qwen3.5")
    devices = meta["gpu"]
    weights = sum(shard.stat().st_size for shard in shards) + (
        projector.stat().st_size if projector else 0
    )
    # Leave space for allocations. ggml performs the actual context and cache fit.
    viable = [d for d in devices if d["free"] >= weights + 512 * 2**20]
    requested = args.device
    chosen = "cpu"
    reason = (
        "CPU requested"
        if requested == "cpu"
        else "no GPU with estimated memory headroom"
    )
    if requested == "auto" and viable:
        chosen = max(viable, key=lambda d: d["free"])["id"]
        reason = "GPU has estimated weight and workspace headroom. Context allocation is checked at load."
    elif requested not in ("auto", "cpu"):
        match = next((d for d in devices if d["id"].lower() == requested.lower()), None)
        if not match:
            raise ValueError(
                f"unavailable GPU {requested}; detected {[d['id'] for d in devices]}"
            )
        chosen = match["id"]
        reason = "explicit device selection"
    p = {
        **meta,
        "model": str(model),
        "input_tokens": args.input_tokens,
        "requested_output_tokens": args.tokens,
        "cpu_weight_cache": str(CACHE / "packed-weights")
        if args.weight_cache
        and sys.platform == "darwin"
        and os.uname().machine == "arm64"
        else None,
        "device": chosen,
        "device_reason": reason,
        "mtp_active": args.mtp == "on",
        "mtp_reason": "explicit selection"
        if args.mtp != "auto"
        else "no verified calibration; automatic MTP disabled",
        "packed_matvec": False,
        "flash_attention": args.attention,
        "threads": args.threads,
        "context": args.context,
        "projector": str(projector) if projector else None,
    }
    compact = getattr(args, "compact_prefill", False)
    if compact:
        p.update(prompt_batch_size=128, context_checkpoints=0)
    lookup = getattr(args, "prompt_lookup", False)
    p["prompt_lookup"] = lookup
    if lookup:
        p.update(mtp_active=False, mtp_reason="prompt lookup selected")
    if projector:
        if args.calibrate:
            raise ValueError("calibration currently measures text workloads")
        return p
    eligible = ["cpu", *(d["id"] for d in viable)] if requested == "auto" else [chosen]

    # Avoid hashing large weights on normal launches: fit the calibration to the
    # local file identity, size and modification time, plus the actual runtime.
    def identity(path):
        st = path.stat()
        return (str(path.resolve()), st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns)

    libs = [
        SERVER,
        *sorted(
            x
            for x in SERVER.parent.iterdir()
            if x.name.startswith("lib") and x.is_file() and not x.is_symlink()
        ),
    ]
    key = [
        [identity(shard) for shard in shards],
        [identity(x) for x in libs],
        list(os.uname())[:3],
        args.threads,
        args.context,
        args.tokens,
        args.attention,
        p["cpu_weight_cache"],
        [(d["id"], d["description"]) for d in devices],
        2,
    ]
    if args.input_tokens is not None:
        key += ["input_tokens", args.input_tokens]
    if compact:
        key += [
            "prompt_batch_size", p["prompt_batch_size"],
            "context_checkpoints", p["context_checkpoints"],
        ]
    if lookup:
        key += ["prompt_lookup", 4, 8, "copy-control-v1"]
    profile = PROFILE / (hashlib.sha256(json.dumps(key).encode()).hexdigest() + ".json")
    rows = json.loads(profile.read_text()) if profile.is_file() else []
    if args.calibrate:
        measured = calibrate(p, eligible, args.tokens)
        PROFILE.mkdir(parents=True, exist_ok=True)
        with profile.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
            existing = json.loads(profile.read_text()) if profile.is_file() else []
            rows = [r for r in existing if r["device"] not in eligible] + measured
            with tempfile.NamedTemporaryFile("w", dir=PROFILE, delete=False) as f:
                json.dump(rows, f)
            os.replace(f.name, profile)
    matches = [
        r
        for r in rows
        if r["device"] in eligible
        and r.get("prompt_lookup", False) == lookup
        and (
            r["mtp"]
            if args.mtp == "on"
            else (r["parity"] and (args.mtp == "auto" or not r["mtp"]))
        )
    ]
    if matches:
        winner = min(matches, key=lambda r: r["seconds"])
        # Expose the best measured alternative on each device so --explain
        # answers both which backend was chosen and how close the other one was.
        p["measured_by_device"] = {
            device: min(
                (row for row in matches if row["device"] == device),
                key=lambda r: r["seconds"],
            )
            for device in sorted({row["device"] for row in matches})
        }
        p["parity_rejections"] = sum(
            r["device"] in eligible and not r["parity"] for r in rows
        )
        p.update(
            device=winner["device"],
            packed_matvec=winner["packed"],
            flash_attention=winner["attention"],
            mtp_active=winner["mtp"],
            device_reason="lowest measured mean completion time across the calibration prompts",
            mtp_reason="explicit selection"
            if args.mtp != "auto"
            else "fastest measured configuration with greedy parity",
            calibration_seconds=winner["seconds"],
            calibration_file=str(profile),
            workload_measurement="local server calibration at requested input length"
            if args.input_tokens is not None
            else "local server calibration on two short prompts",
        )
    elif lookup and any(r["device"] in eligible for r in rows):
        raise ValueError("no measured prompt-lookup configuration matched standard greedy output on the requested device")
    elif args.input_tokens is not None:
        measured = None if lookup else release_choice(p, args, eligible, ROOT, SERVER)
        if measured:
            p.update(measured)
        else:
            p["workload_measurement"] = (
                "no matching measured configuration; run --calibrate with the same arguments"
            )
    return p


def calibration_texts(count):
    # Prefixes of project documentation and real model code exercise different inputs.
    source = CACHE / "llama-src"
    groups = (
        [ROOT / "README.md", *sorted((source / "docs").rglob("*.md"))],
        [ROOT / "engine/graph.mojo", *sorted((source / "src").rglob("*.cpp"))],
    )
    result = []
    for paths in groups:
        parts = []
        remaining = count * 8
        for path in paths:
            with path.open(encoding="utf-8", errors="replace") as stream:
                content = stream.read(remaining)
            parts.append(content)
            remaining -= len(content)
            if remaining <= 0:
                break
        result.append("\n".join(parts))
    return result


def calibrate(plan, devices, tokens):
    prompts = (
        "The three primary colors of light are",
        "Write a Python function that checks whether a number is prime.\n\ndef is_prime(n):\n    ",
    )
    input_tokens = plan.get("input_tokens")
    if input_tokens is not None:
        prompts = calibration_texts(input_tokens)
    elif plan.get("prompt_lookup"):
        prompts = (
            "Copy: red blue green gold black white silver grey orange yellow violet brown.\nCopy: red blue green gold",
            prompts[1],
        )
    if input_tokens is None and plan["context"] < tokens + 32:
        raise ValueError(
            "calibration needs room for the requested output and both prompts"
        )
    rows = []
    for device in devices:
        reference = None
        packed_options = (
            [False, True]
            if device == "cpu"
            and bool({"q4_0", "q4_K", "q5_K", "q6_K", "q8_0"} & plan["formats"].keys())
            and os.uname().machine in {"aarch64", "arm64"}
            else [False]
        )
        # For auto, compare the backend's recommended attention with explicit
        # unfused attention. Preserve an explicitly requested attention mode.
        attentions = (
            ["auto", "off"]
            if plan["flash_attention"] == "auto"
            else [plan["flash_attention"]]
        )
        # Standard greedy outputs are the reference for either draft method.
        modes = [(False, False)]
        if plan.get("prompt_lookup"):
            modes.append((False, True))
        elif plan["mtp"] and tokens > 1:
            modes.append((True, False))
        for attention, packed, (mtp, lookup) in product(attentions, packed_options, modes):
            config = dict(
                plan, device=device, mtp_active=mtp, prompt_lookup=lookup, flash_attention=attention
            )
            env = runtime_env(config, packed)
            times, outputs = [], []
            proposed = accepted = 0
            if reference is None and (packed or mtp or lookup):
                continue
            try:
                with session(command(config), env) as path:
                    request(
                        path,
                        "/completion",
                        {"prompt": "Warm up.", "temperature": 0, "n_predict": 8},
                    )
                    examples = list(prompts)
                    if input_tokens is not None:
                        def encode(text):
                            return request(path, "/tokenize", {"content": text, "add_special": False})["tokens"]

                        for i, text in enumerate(prompts):
                            ids = encode(text)
                            examples[i] = (
                                ids * ((input_tokens + len(ids) - 1) // len(ids))
                            )[:input_tokens]
                        if plan.get("prompt_lookup"):
                            lead, repeat = encode("Passage:\n"), encode("\nCopy the passage exactly:\n")
                            body_n = input_tokens - len(lead) - len(repeat) - 8
                            if body_n >= 16:
                                body = examples[0][:body_n]
                                examples[0] = lead + body + repeat + body[:8]
                    for _ in range(2):
                        for prompt in examples:
                            r = request(
                                path,
                                "/completion",
                                {
                                    "prompt": prompt,
                                    "temperature": 0,
                                    "ignore_eos": True,
                                    "cache_prompt": False,
                                    "n_predict": tokens,
                                    "return_tokens": True,
                                },
                            )
                            t = r["timings"]
                            proposed += t.get("draft_n", 0)
                            accepted += t.get("draft_n_accepted", 0)
                            if (
                                input_tokens is not None
                                and t["prompt_n"] != input_tokens
                            ):
                                raise RuntimeError(
                                    "calibration processed a different input length"
                                )
                            if len(r["tokens"]) != tokens or (
                                mtp and not t.get("draft_n")
                            ):
                                raise RuntimeError("incomplete calibration run")
                            times.append((t["prompt_ms"] + t["predicted_ms"]) / 1000)
                            outputs.append(r["tokens"])
            except (OSError, RuntimeError, http.client.HTTPException) as error:
                print(
                    json.dumps(
                        {
                            "device": device,
                            "attention": attention,
                            "packed": packed,
                            "mtp": mtp,
                            "prompt_lookup": lookup,
                            "error": str(error)[-600:],
                        }
                    ),
                    file=sys.stderr,
                    flush=True,
                )
                continue
            if reference is None:
                reference = outputs[: len(prompts)]
            row = {
                "device": device,
                "packed": packed,
                "attention": attention,
                "mtp": mtp,
                "seconds": statistics.mean(times),
                "parity": all(
                    ids == reference[i % len(prompts)] for i, ids in enumerate(outputs)
                ),
            }
            if plan.get("prompt_lookup"):
                row.update(prompt_lookup=lookup, draft_tokens=proposed, accepted_draft_tokens=accepted)
            rows.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)
    if not rows:
        raise RuntimeError("all calibration modes failed; see diagnostics above")
    return rows


def command(p):
    gpu = p["device"] != "cpu"
    cmd = [
        str(SERVER),
        "-m",
        p["model"],
        "-dev",
        p["device"] if gpu else "none",
        "-ngl",
        "999" if gpu else "0",
        "-t",
        str(p["threads"]),
        "-tb",
        str(p["threads"]),
        "-c",
        str(p["context"]),
        "-np",
        "1",
        "-fa",
        p.get("flash_attention", "on"),
        "--cache-prompt" if p.get("cache_prompt") else "--no-cache-prompt",
        "--no-warmup",
        "--reasoning",
        "off",
    ]
    if not gpu:
        cmd += ["--no-op-offload", "--no-kv-offload", "--no-mmproj-offload"]
    if p.get("prompt_lookup"):
        cmd += ["--spec-type", "ngram-simple", "--spec-ngram-simple-size-n", "4", "--spec-ngram-simple-size-m", "8"]
    elif p["mtp_active"]:
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", "3"]
        if not gpu:
            cmd += ["--spec-draft-device", "none", "--spec-draft-ngl", "0"]
    if p["projector"]:
        cmd += ["--mmproj", p["projector"]]
    if "context_checkpoints" in p:
        cmd += ["--ctx-checkpoints", str(p["context_checkpoints"])]
    if p.get("prompt_batch_size"):
        cmd += ["-b", str(p["prompt_batch_size"]), "-ub", str(p["prompt_batch_size"])]
    return cmd


class UnixHTTP(http.client.HTTPConnection):
    def __init__(self, path, timeout):
        super().__init__("localhost", timeout=timeout)
        self.path = path

    def connect(self):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(self.timeout)
        self.sock.connect(self.path)


def request(path, endpoint, body=None, timeout=None):
    conn = UnixHTTP(str(path), timeout)
    try:
        conn.request(
            "GET" if body is None else "POST",
            endpoint,
            None if body is None else json.dumps(body),
            {"Content-Type": "application/json"},
        )
        reply = conn.getresponse()
        data = json.loads(reply.read())
        if reply.status != 200:
            raise RuntimeError(str(data)[:800])
        return data
    finally:
        conn.close()


@contextlib.contextmanager
def session(cmd, env=None):
    with tempfile.TemporaryDirectory(prefix="qlab-", dir="/tmp") as tmp:
        path = Path(tmp) / "api.sock"
        with (Path(tmp) / "server.log").open("w+") as log:
            proc = subprocess.Popen([*cmd, "--host", str(path)], stdout=log, stderr=log, env=env)
            try:
                deadline = time.monotonic() + 300
                while time.monotonic() < deadline and proc.poll() is None:
                    if path.exists():
                        try:
                            if request(path, "/health", timeout=2).get("status") == "ok":
                                break
                        except (OSError, RuntimeError):
                            pass
                    time.sleep(0.1)
                else:
                    log.seek(0)
                    raise RuntimeError("local server failed: " + log.read()[-2600:])
                yield path
            finally:
                if proc.poll() is None:
                    proc.terminate()
                try:
                    proc.wait(10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def chat(path, prompt, image, tokens):
    content = [{"type": "text", "text": prompt}]
    if image:
        img = Path(image)
        mime = mimetypes.guess_type(img)[0]
        if mime not in ("image/png", "image/jpeg", "image/webp"):
            raise ValueError("use a PNG, JPEG or WebP image")
        content.insert(
            0,
            {
                "type": "image_url",
                "image_url": {
                    "url": "data:" + mime + ";base64," + base64.b64encode(img.read_bytes()).decode()
                },
            },
        )
    return request(
        path,
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": content}],
            "temperature": 0,
            "max_tokens": tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default=DEFAULT)
    parser.add_argument("--file", help="exact GGUF filename for a Hub repo[@revision]")
    parser.add_argument(
        "--device", default="auto", help="auto, cpu, or exact device ID such as MTL0"
    )
    parser.add_argument("--mtp", choices=["auto", "on", "off"], default="auto")
    parser.add_argument("--prompt-lookup", action="store_true", help="propose repeated text with a 4-token lookup and up to 8 draft tokens")
    parser.add_argument(
        "--attention",
        choices=["auto", "on", "off"],
        default="auto",
        help="let the scheduler fit flash attention to supported shapes or override it",
    )
    parser.add_argument(
        "--input-tokens",
        type=int,
        help="expected prompt length for configuration selection and calibration",
    )
    parser.add_argument(
        "--compact-prefill",
        action="store_true",
        help="use 128-token prompt batches and zero prompt rollback checkpoints to reduce working memory",
    )
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--weight-cache",
        action="store_true",
        help="keep verified Apple CPU repacks on disk and map them as reclaimable pages",
    )
    parser.add_argument("--mmproj")
    parser.add_argument(
        "--cache-prompt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="reuse matching prompt tokens between requests on the local server",
    )
    parser.add_argument("--image")
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--port", type=int, default=8080)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--serve", action="store_true")
    group.add_argument("--explain", action="store_true")
    group.add_argument(
        "--calibrate",
        action="store_true",
        help="time both devices and available MTP / packing options on two greedy workloads",
    )
    group.add_argument("--prompt", default="What are the primary colors of light?")
    a = parser.parse_args()
    if a.tokens <= 0 or not 0 < a.port < 65536:
        parser.error("invalid token count or port")
    if a.prompt_lookup and a.mtp == "on":
        parser.error("select one draft method: --prompt-lookup or --mtp on")
    p = plan(a, resolve(a.model, a.file))
    p["cache_prompt"] = a.cache_prompt
    cmd = command(p)
    if a.explain or a.calibrate:
        print(json.dumps(p, indent=2))
        return
    env = runtime_env(p, p["packed_matvec"])
    if a.serve:
        os.execve(cmd[0], cmd + ["--host", "127.0.0.1", "--port", str(a.port)], env)
    with session(cmd, env) as path:
        reply = chat(path, a.prompt, a.image, a.tokens)
        print(reply["choices"][0]["message"]["content"])


if __name__ == "__main__":
    try:
        main()
    except (
        OSError,
        RuntimeError,
        ValueError,
        ImportError,
        subprocess.CalledProcessError,
    ) as e:
        sys.exit(str(e))
