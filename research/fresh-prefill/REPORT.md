# Fresh Qwen3.5-4B prefill on Apple M4

The launcher's measured 4K route now uses the eight-group Metal kernel when the verified library is installed. It finished 4,064 inputs plus 32 outputs at **1.051× the speed of the previous release in the median pair**, with five wins in six prompts. The separate compact policy reduces peak process memory by 28–33% on the tested workloads.

```sh
experiments/build_gdn_prefill.sh gdn-groups
python3 engine/launch.py Qwen/Qwen3.5-4B --device MTL0 --context 4096 --input-tokens 4064 --tokens 32 --explain
```

The `metal_prefill` field reports the selected library, its measured whole-request latency and the paired comparisons. The device-selection table still describes the measurements used to choose Metal. A matching local calibration takes priority. The measured kernel route requires the ordinary prefill policy, a matching model, host, release build and experimental library digest. Other shapes use their existing selection. A live `--serve` request loaded the recorded Metal library, evaluated all 4,064 inputs with zero cache hits and returned all 32 pristine token IDs. Use `--serve` in place of `--explain` to run it. [Verified workload record](kernel-dispatch.json) · [Public server and dynamic loader check](routed-server.json)

## What the memory option changes

`--compact-prefill` uses a 128-token logical batch and physical microbatch, and allows zero recurrent prompt rollback checkpoints. The comparison uses the project's measured 512-token batches with the pinned server's ordinary checkpoint policy. Both paths evaluate every input token. Callers serving repeated conversations can keep the ordinary checkpoint policy for prefix reuse. Compact prefill has its own calibration key and `--explain` reports batch size, checkpoint count, latency and peak physical footprint for the measured model, binaries, Mac and request shape.

```sh
python3 engine/launch.py Qwen/Qwen3.5-4B --device MTL0 --attention on --context 4096 --tokens 32 --compact-prefill --serve
```

The public CLI generated the expected answer to a short arithmetic request, selected the compact workload record at 992 inputs, and kept its live calibration separate from the ordinary profile. All 64 tested existing launcher argument combinations retained their original server command, and the fixed CPU evaluation reproduced the reference input and output hashes with the same binaries. [Live CLI and calibration](launcher.json) · [Evaluator verification](evaluator.json)

### Measurements

The peak process footprint fell in all six project pairs. At 992 inputs, the median fell from **483 to 322 MiB**. At 4,064 inputs, it fell from **589 to 421 MiB**. Pristine llama.cpp also benefits from these server settings. Its compact configuration used about 21–23 MiB less charged memory than the project's at the same lengths.

| Inputs + outputs | Build and setting | First token | Complete request | Prompt tok/s | Decode tok/s | Peak physical | End RSS |
|---|---|---:|---:|---:|---:|---:|---:|
| 992 + 32 | Project, ordinary | 8.69 s | 11.62 s | 114.5 | 11.3 | 483 MiB | 3,039 MiB |
| 992 + 32 | Project, compact | 8.49 s | 13.01 s | 117.0 | 8.7 | 322 MiB | 2,940 MiB |
| 992 + 32 | Pristine, ordinary | 9.03 s | 11.94 s | 110.1 | 10.2 | 462 MiB | 3,106 MiB |
| 992 + 32 | Pristine, compact | 8.87 s | 11.97 s | 112.0 | 10.4 | 301 MiB | 2,948 MiB |
| 4,064 + 32 | Project, ordinary | 37.77 s | 41.02 s | 108.3 | 9.6 | 589 MiB | 3,204 MiB |
| 4,064 + 32 | Project, compact | 33.29 s | 40.97 s | 122.6 | 6.3 | 421 MiB | 3,040 MiB |
| 4,064 + 32 | Pristine, ordinary | 36.64 s | 40.06 s | 110.9 | 9.2 | 564 MiB | 3,209 MiB |
| 4,064 + 32 | Pristine, compact | 39.78 s | 42.73 s | 102.3 | 10.5 | 398 MiB | 3,045 MiB |

Each cell is a median. One of four 992-token project requests and one of two 4,064-token requests finished sooner under compact prefill. One compact 992-token trial decoded at 2.7 tok/s. Keeping that observation matters for anyone budgeting whole-request latency. The project and the reference returned identical 32-token continuations at both settings on all six excerpts.

Fine lines join runs on the same prompt. Diamonds show the median at each setting. The numbers below each build name give the prompt batch size. macOS peak physical footprint includes process-charged allocations. The 2.74 GB memory-mapped GGUF also occupies resident pages. The companion JSON records RSS separately.

![Paired request times and peak process footprint at two prompt lengths](fresh-requests.png)

A separate diagnostic request shows where much of the memory went. With 512-token batches the server saved **two 50.251 MiB recurrent checkpoints**. Disabling them at the same batch size reduced the serialized slot from 182.75 to 82.25 MiB. The project's peak physical footprint in those two diagnostic processes was 485 and 336 MiB, respectively. Reducing the batch to 128 brought it to 320 MiB. The no-checkpoint slot was byte-identical for both project batch sizes and for pristine at batch 128. The ordinary slot was byte-identical across the two standard builds and the eight-group kernel. All six diagnostic continuations matched. [Checkpoint and slot evidence](trace-fresh-128-992-0.json)

### How we picked the smaller batch

One 992-token request per setting screened batch sizes of 128, 256, 512 and 1,024 with checkpoints disabled. A 512-token control kept the ordinary checkpoint policy. The 128-token arm finished first in this screen. Four different excerpts at 992 tokens and two at 4,064 then tested that choice. The figure shows the complete screen, including the slower configurations. [Screen observations](screen-992-0.json)

![Screening times split between the first token and remaining output](batch-screen.png)

## Testing the Metal kernel

Qwen3.5-4B uses Gated DeltaNet in 24 of its 32 blocks. The GGUF describes 16 key heads, 32 value heads and a state width of 128. Both experiments target prefill chunks of at least 32 tokens. Smaller chunks follow the original dispatch. Neither needs a new model graph.

The first shader updated two state rows per SIMD group so neighboring rows could share a key, query and scalar gate. A native trace recorded 24 dispatches at the 32-token boundary. All 32 greedy tokens matched, but the full-vocabulary FP32 logits and serialized recurrent state differed at the end of prefill and again after generation. It failed the release criterion. In a deterministic standalone 512-token call, its median paired speedup was 1.60× over four process pairs. About 1.82 million of 2.62 million output/state floats differed. The largest absolute difference was 6.52e−9 and the relative L2 error was 9.15e−8. These values describe the isolated operator on synthetic inputs. On two real 4B prefixes of 197 and 342 tokens, all 64 teacher-forced greedy choices matched pristine, while the largest absolute full-model logit differences were 0.0100 and 0.0600. The recurrent-state tensor differences reached 0.0119. This quantifies how a small per-operator difference can propagate across layers. [Teacher-forced logit and state errors](gdn-prefill-drift.json) [Two-row shader patch](../../experiments/gdn-prefill.patch) · [Native comparisons](gdn-prefill-correctness.json) · [Operator timings and elementwise errors](gdn-prefill-operator.json)

The second change keeps one state row per SIMD group and raises the number of SIMD groups per threadgroup from four to eight on supported 128-wide prefills. Native checks against both the release and pristine llama.cpp matched all 32 greedy token IDs, both full-vocabulary FP32 vectors and both serialized recurrent-state snapshots **in all four cases**. The tests cover 32, 993 and 4,064 input tokens on 4B, plus a 513-token 0.8B prompt that ends in a one-token tail. Dynamic-loader and kernel dispatch traces confirm execution of the experimental library. [Small scheduling patch](../../experiments/gdn-groups.patch) · [Native correctness and executed chunk sizes](gdn-groups-correctness.json)

At 992 inputs, the eight-group kernel finished in **12.65 s** median, the release in **13.91 s**, and pristine in **12.76 s**. Comparing within each prompt gives **1.055×** over the release (4/6 wins, range 0.966–1.107×) and **1.034×** over pristine (3/6 wins, range 0.816–2.219×). The largest ratio came from a 27.09 s pristine request. The project normally requires at least 80% paired wins and a 3% median latency reduction to promote a speed change. With six pairs that takes five wins. [Promotion criteria](../../experiments/research.py)

For the isolated operator, each point is the ratio of two process medians. Each process ran two warmups and eight synchronized submissions with nonzero deterministic inputs. Four process pairs alternate order at each size. The synthetic benchmark uses the 4B head dimensions and contiguous inputs, with no fused state-cache copy. The left panel's 1- and 31-token controls use the original dispatch in both builds. Their spread shows the scale of timing noise on this Mac. In each request panel, each line connects the same excerpt across builds and the diamonds show medians. [Operator implementation](../../experiments/gdn_metal_bench.cpp) · [Eight-group raw samples](gdn-groups-operator.json)

![Paired operator speed and complete request latency](kernel-to-request.png)

At **4,064 inputs + 32 outputs**, the eight-group kernel finished in 39.61 s median, the release in 41.94 s, and pristine in 41.04 s. The first two prompts both favored the candidate over the release. In the four added after that result, the candidate won **3/4** against the release (median paired speedup 1.043×) and **3/4** against pristine (1.040×).

| 4K comparison, six prompts | Candidate wins | Median paired speedup | Range across prompts |
|---|---:|---:|---:|
| Eight groups over release | 5/6 | 1.051× | 0.981–1.446× |
| Eight groups over pristine | 4/6 | 1.040× | 0.851–1.455× |

All 12 kernel comparison blocks across both lengths produced identical 32-token continuations on all three builds. The comparisons above use ratios within each prompt, so dividing the two marginal medians can give a different number. [Matched kernel and operator statistics](kernel-summary.json)

## Experimental conditions

The pinned `unsloth/Qwen3.5-4B-GGUF` Q4_K_M file has SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`. The machine is a base M4 with 32 GiB of unified memory on AC power with Low Power Mode enabled. A system-wide sample during the study showed 18,957.5 MiB of swap in use. The reference is the unmodified Unsloth llama.cpp source at `963971fd8d6e3a8f3c9fb980c1f4a4aea3cf499a`. The release and experimental engine use the project's Mojo graph. The Metal kernels run through ggml. [Binary, host, weights and corpus fingerprints](environment.json)

Each timed arm started its own server, performed a short unrelated warmup, then received an exact-length tokenized excerpt of real documentation or code followed by a parcel-code question. The client timed from sending the token IDs through the first output ID and the end of the HTTP event stream. All timed requests generated 32 greedy tokens, reused zero input tokens, enabled flash attention, fully offloaded the model and used four host threads. Tokenization and model loading fall outside the interval. Server counters provide prompt and decode throughput. Every arm in a block used the same input hash. The one-sequence runs were serial. The four 1K scheduling blocks balance every build and setting across order positions. The two 4K compact-policy blocks are descriptive. For the shader, each set of six blocks covers all permutations of the three builds. We extended the 4K shader study after the candidate won the initial two release comparisons, and report the next four separately. The Mac was in active use and individual stalls remain in the results. [Streaming experiment](../../experiments/fresh_prefill.py) · [Paired summary](summary.json)

### Outside comparison

A separate MLX experiment on a 16 GB base M4 reports **38.3 generated tokens/s** as the mean of five runs in its raw JSON. Its README quotes 36.5. The raw run used MLX 4-bit weights, a short question and up to 200 output tokens. Its code divides the count of all emitted chunks by elapsed time after the first chunk. Our server records the intervals between 32 generated tokens after a much longer prefix. The local pristine comparison uses identical inputs, weights and timing boundaries. [External raw measurements](https://raw.githubusercontent.com/AayanHidol/qwen-m4-benchmark/main/benchmark_results.json) · [Author's timing code](https://raw.githubusercontent.com/AayanHidol/qwen-m4-benchmark/main/benchmark_qwen35.py) · [Published README](https://github.com/AayanHidol/qwen-m4-benchmark)

## Reproduce on the Mac

Use the project's pinned weights, both builds and the release probes. These commands create a separate results directory. The plotting command requires Matplotlib and the optional `--drift` check uses NumPy.

```sh
trial=.cache/repeat-fresh-prefill
python3 experiments/fresh_prefill.py screen --output "$trial"
python3 experiments/fresh_prefill.py confirm --candidate fresh-128 --output "$trial"
python3 experiments/fresh_prefill.py holdout --candidate fresh-128 --output "$trial"
experiments/build_gdn_prefill.sh gdn-groups
python3 experiments/check_gdn_prefill.py gdn-groups --output "$trial"
python3 experiments/check_gdn_prefill.py gdn-groups --operator --output "$trial"
experiments/build_gdn_prefill.sh gdn-prefill
python3 experiments/check_gdn_prefill.py gdn-prefill --operator --output "$trial"
python3 experiments/check_gdn_prefill.py gdn-prefill --drift --output "$trial"
python3 experiments/fresh_prefill.py trace --candidate fresh-128 --output "$trial"
python3 experiments/fresh_prefill.py kernel --output "$trial"
python3 experiments/fresh_prefill.py kernel-holdout --output "$trial"
python3 experiments/prefill_figures.py --kernel --output "$trial"
```

To serve with the verified eight-group test library, use the isolated build produced above. This starts the same project graph and Metal runtime used by the kernel experiment, with one text slot and the ordinary 512-token prefill schedule.

```sh
LAB_VARIANT=mojo DYLD_LIBRARY_PATH="$PWD/.cache/gdn-groups/bin" \
  .cache/gdn-groups/bin/llama-server -m .cache/models/Qwen3.5-4B-Q4_K_M.gguf \
  -dev MTL0 -ngl 999 -t 4 -tb 4 -np 1 -c 4096 -b 512 -ub 512 \
  -fa on --no-cache-prompt --no-warmup --reasoning off --host 127.0.0.1 --port 8080
```

The rejected two-row prototype has an independent build. Run `experiments/build_gdn_prefill.sh gdn-prefill` and then `python3 experiments/check_gdn_prefill.py gdn-prefill --output "$trial"` to reproduce the failed byte-level gate.
