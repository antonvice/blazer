"""Measure existing Metal workers on the pinned 4B GGUF. Never load a second worker concurrently."""
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, "research/blazer-quant")
from chats import measure, panel, server


def winner(runs):
    best, threshold = "standard", .90
    if len(runs["standard"]) != 2 or any(len(rows) != 3 for rows in runs["standard"]):
        raise ValueError("Incomplete reference run")
    for choice, trials in runs.items():
        if choice == "standard" or len(trials) != 2 or any(len(rows) != 3 for rows in trials):
            continue
        ratios = []
        for control, trial in zip(runs["standard"], trials, strict=True):
            if not all(a["generated"] == b["generated"] == 32 and (a["answer"], a["prompt"]) == (b["answer"], b["prompt"])
                       for a, b in zip(control, trial, strict=True)):
                break
            ratios.append(statistics.geometric_mean(b["seconds"]/a["seconds"] for a, b in zip(control, trial)))
        if len(ratios) == 2 and max(ratios) < threshold:
            best, threshold = choice, max(ratios)
    return best


def tune():
    chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    if not chip.startswith(("Apple M4", "Apple M5")):
        raise SystemExit("Tuning currently targets M4 and M5 Metal workers")
    out = Path(tempfile.mkdtemp(prefix="tune-", dir=".cache/native"))
    model = Path(".cache/models/Qwen3.5-4B-Q4_K_M.gguf").absolute()
    configs = {"standard": []}
    for name, path, shader in [("qkv", "step/metal", "qkv2"), ("ffn", "inline/single", "verify")]:
        if all((Path(".cache") / path / f).is_file() for f in ("libggml-metal.1.dylib", shader+".metallib")):
            configs[name] = ["--mojo-"+name]
    if len(configs) == 1:
        raise SystemExit("Build one of the Mojo overlays first. See research/blazer-quant/hardware")
    print(out, flush=True)
    runs = {k: [] for k in configs}
    for i, name in enumerate([*configs, *reversed(configs)]):
        if subprocess.check_output(["sysctl","-n","kern.memorystatus_vm_pressure_level"]).strip()!=b"1":
            raise SystemExit("Memory pressure elevated")
        d = out / str(i)
        d.mkdir()
        with server(d, "blazer", model=model, context=4096, native_options=["--device","metal","--fit","on",*configs[name]]) as port:
            measure(port,panel[0])
            rows = [measure(port,(key,32,text)) for key,_,text in panel[2:]]
            runs[name].append(rows)
        print(name, [round(x["seconds"],3) for x in rows], flush=True)
    best = winner(runs)
    if best != "standard":
        env = {**os.environ, "LAB_STEP_TRACE": "1", "LAB_AIR_TRACE": "1"}
        probe = subprocess.run(["./blazer", "run", "Return just the number. What is 17 plus 26?",
                                "--device", "metal", "--tokens", "12", *configs[best]],
                               text=True, capture_output=True, env=env, check=True, timeout=180)
        marker = "STEP_HIT 7" if best == "qkv" else "LAB_AIR dispatch"
        if marker not in probe.stderr or probe.stdout.strip() != "43":
            raise SystemExit("Selected kernel failed its dispatch or answer check")
    result = dict(chip=chip,system=os.uname().release,selected=best,runs=runs)
    (out/"results.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    tmp = out/"profile"
    tmp.write_text(f"{chip}|{os.uname().release}\n{best}\n")
    tmp.replace(out.parent/"metal-4b.profile")
    print("Selected",best)


if __name__ == "__main__":
    tune()
