# Measuring long Qwen3.5-4B inputs on Apple M4

Use the [adaptive worker setup](../affine-smart/REPRODUCE.md) including its Mojo graph, 4-bit group-64 MLX conversion, M4 Metal libraries, BF16 MTP head and vocabulary-only GGUF. The full build applies the [new dispatch changes](worker.patch) to the earlier adaptive worker in the local build cache. Set no LAB overrides during the comparison.

```bash
set -eu
a=research/affine-long
d=.cache/affine-long
bash "$a/build.sh"
.cache/mojo/bin/mojo build -O3 engine/cli.mojo -o .cache/native/blazer
.cache/bench001/lm/bin/python "$a/inputs.py"
cmp "$d/sources.json" "$a/sources.json"
sha256sum -c "$a/weights.sha256"
./blazer mlx --mtp-adaptive --stdin 32 < "$d/1024.txt"
```

Use plain UTF-8 user text for stdin. The worker adds the same user and empty thinking template as for a command-line question. The generated .json inputs contain the template already and go directly to the worker.

## Documents

[Inputs](inputs.py) concatenates distinct llama.cpp manuals in the order listed in the [manifest](sources.json), escaping special-token openers in the body. The files are from the local unslothai/llama.cpp b13146-mix-b2e591c source tree. It takes successively longer excerpts, ending at tokenizer boundaries. No repeated padding, prior conversation or cache reuse. The tokenizer-only Python step computes input token IDs without loading weights. Both workers must independently reproduce the same SHA-256 over the entire ID sequence. The question following each excerpt asks which HTTP and JSON libraries the server introduction names and how they are used. The simple content check looks for httplib and nlohmann::json in the generated text. It does not grade the rest of the answer.

## Run

Use a new output directory for each run. Run the commands in sequence. The runner holds a local lock and waits for normal macOS memory pressure before each launch. Stock uses the [existing adapter](../v0.01/mlx_worker.py) and the installed MLX 0.32.4 and MLX-LM 0.32.2 without overrides. Its default prompt step is 2,048. The Metal worker runs one sequence with up to 128 input rows in a chunk. The same GPU also runs the learned MTP head. The first output is available before the last chunk primes that head.

```bash
out=$(mktemp -d "$d/trial-XXXXXX")
node "$a/run.mjs" "$out/sweep.jsonl" mlx/128 mlx/512 mlx/1024 mlx/2048 mlx/4096 mlx/8192 mlx/16384 mlx/32768 mlx/65536
bash "$a/build.sh" check
"$d/check" > "$out/check.jsonl"
node "$a/edges.mjs" > "$out/edges.jsonl"
node "$a/run.mjs" "$out/sweep.jsonl" mojo/128 mojo/512 mojo/1024 mojo/2048 mojo/4096 mojo/8192 mojo/16384 mojo/32768 mojo/65536
bash "$a/repeat.sh" "$out"
bash "$a/repeat.sh" "$out" stock
node "$a/report.mjs" "$out/sweep.jsonl"
```

The [kernel check](check.mm) compares attention on deterministic nonzero histories against the scalar FP32-cache Metal path. It checks both sides of the switch at eight queries, partial tiles, causal masking, and the last legal position. Its relative L2 threshold is 0.005. The draft projection has the same tolerance against the BF16 GEMV. The packed Q4 projection must be exactly equal. Per-matrix timing alternates order for eight pairs after warmup. [Boundary cases](edges.mjs) cover a prompt crossing the old limit, a fresh short request after that prompt, overflows and recovery. Control mode uses the old computation with the larger context allocation.

## Measures

The [repeat](repeat.sh) reruns stock at 32K and compares the previous and new execution paths at 2K in both orders. The second invocation completes the other eight stock inputs in descending order. Both record a timestamp, macOS pressure level and load averages every ten seconds. All 127 pressure samples were normal. I edited the first monitoring wrapper during execution. It reported a shell parsing error on exit after the runner had recorded all five results. The analysis verified all five rows and process intervals. The revised wrapper passed syntax checks and completed the remaining eight runs.

The original [sweep](sweep.jsonl) remains unchanged. The figures use the whole second stock pass and retain the initial stock times in the latency figure. The [pilot](pilot.jsonl) used the original 1,024-token adaptive worker on shorter inputs. The initial [kernel screen](screen.jsonl) preceded the [change to consecutive KV reads](split.patch).

Each process loads one engine, warms it with an excluded six-token request, runs one measured request and exits. The runner records nonoverlapping process intervals and peak process footprint in bytes using macOS /usr/bin/time -l, including loading and warmup. GB uses decimal units. This metric is different from Metal allocations, RSS and system-wide RAM consumption. First-token and completion clocks are worker-side wall times that include tokenization. They exclude process launch, model load, warmup, external waiting and printing the final reply. The CLI prints after completion.

Effective input rate divides prompt tokens by time to first token. It includes first-token sampling. Generation rate divides tokens after the first by remaining request time. Only like-length outputs support a direct completion comparison. The [report](report.mjs) validates inputs, request limits, timestamps and non-overlap before scoring. Run `node research/affine-long/report.mjs` with Node and librsvg to regenerate the archived graphs without a GPU.
