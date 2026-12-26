# Qwen4 35B A3B · Blazer's first low-bit MoE

**A working local derivative.** The decoder shard has 35,896,231,808 parameters in 11,849,207,296 payload bytes, or **2.641 bits per weight**. The separate 11.52 GB embedding file is essential. Total disk size across both GGUFs is 23,380,472,288 bytes. The 2.6 label applies to the first shard’s payload only.

This experiment uses [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B). We reused packed codes from [Ora 2.6 bpw](https://huggingface.co/oracomputing/Qwen4-35B-A3B-Ora-GGUF) and [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF). Both provided important parts of this file. Our changes are the scale fitting, precision allocation and measurement workflow. We did no fine-tuning of Qwen.

## How it was built

1. Verify the [two publisher files](pins.json), the [BF16 decoder and the Unsloth importance matrix](source.json). Both published embedding shards are byte-identical. Holding that table fixed avoided downloading a third 40.96 GB BF16 shard. The other two BF16 shards include all 120 routed matrices of the 40 primary layers. They are the target for the fit.
2. For each gate, up and down matrix, decode both published versions. The [Mojo SIMD kernel](fit.mojo) computes weighted dot products over every 256-weight block using the channel energies from the importance matrix. The local least-squares scale multiplier is the weighted dot product between original and decoded values divided by the weighted squared norm of the decoded values.
3. [Normalize the fitted scales](fit.cpp) for each expert to preserve its original quantized output energy under the diagonal approximation. Round to FP16 and reject any expert update that raises the reconstruction error. Only the leading two bytes of each accepted IQ block can change. The scale changes affect 123,134,814 of 125,829,120 selected blocks.
4. Choose a single storage type per matrix. For identical types keep the candidate with the lower score. Rank by 75% usage-weighted error and 25% worst expert error. The existing [allocator](../recipe.mjs) selects within a routed payload budget of 9,436,135,424 bytes. This leaves at least 1 MiB relative to Ora for metadata. We also measured [indexed Metal matrix products](profile.json) on the M4. Every tested latency penalty failed to improve all four passes, so [the selector](selection.json) retained the quality-only solution.
5. [Export](export.cpp) using Ora's tensor order, non-routed weights and inactive prediction head. The [plan](plan.txt) selects 15 matrices with Ora codewords (0) and 105 with Unsloth codewords (1). It rewrites the selected scales. The complete file passed all 120 type checks and the combined byte limit. Development artifacts remain local.

| File | IQ2_XXS | IQ2_XS | IQ2_S | IQ3_XXS | Routed bytes | Total bytes |
|---|---:|---:|---:|---:|---:|---:|
| Ora | 30 | 45 | 45 | 0 | 9,437,184,000 | 23,388,860,896 |
| Unsloth | 48 | 40 | 24 | 8 | 9,311,354,880 | 23,396,782,368 |
| Blazer | 36 | 44 | 35 | 5 | 9,428,795,392 | 23,380,472,288 |

The mean of 120 per-matrix usage-weighted errors was 0.09603 for Ora, 0.08940 for Unsloth and 0.08605 for Blazer. Selecting the codewords alone gave 0.08631 before scale fitting. Most of this proxy improvement therefore came from allocation. We used these same statistics to choose the model. They cannot establish a user-visible quality improvement. [First 60 matrices](part1.txt) · [Last 60 matrices](part2.txt). Each row gives name, type, bytes, fitted mean, fitted worst, source ID and original mean.

## Matched requests on Apple M4

![Blazer, Ora and Unsloth 64-token requests](benchmark.png)

| File | First text | Decode | Full request | Peak footprint | Exact ID |
|---|---:|---:|---:|---:|---:|
| Ora 2.6 bpw | 1.43 s | 6.35 tok/s | 11.15 s | 7,179 MiB | 2/2 |
| Blazer | 1.53 s | 6.89 tok/s | 10.66 s | 7,199 MiB | 0/2 |
| Unsloth UD-IQ2_XXS | 1.92 s | 5.47 tok/s | 13.21 s | 7,180 MiB | 2/2 |

Blazer finished first in 5 of 6 pairs against each file. By paired geometric mean time, it took 6.6% less time than Ora (3.0% in the forward pass and 10.1% in reverse) and 17.4% less than Unsloth (16.9% and 17.9%). Ora showed text sooner. Blazer returned `**B-904**` twice on a request for the bare ID `B-904`. A strict parser would reject both responses. Keep the existing defaults.

This panel used the same runtime, the [three original prompts](../chats.py) and the [measurement protocol](../m4.md#chat-requests--one-test-worker-at-a-time). We launched Ora, Blazer, Unsloth, Unsloth, Blazer and Ora separately. Each launch had a warmup, one extraction, then three 64-token answers. All timings above are medians. The footprint is the highest macOS process measurement across the two launches. It can exclude file-backed pages. The 6 GiB cache was held fixed for every file. Other applications were active. Absolute speeds were lower than in the previous session. The small panel cannot establish a general lead.

[Six raw launches](paired/chats/) · [Per-request times](results.json) · [Recalculate](../hardware/results.mjs)

[Perplexity](./ppl.txt) on four 256-token chunks of the llama.cpp grammar guide was **4.80 ± 0.47 for Blazer**, **4.61 ± 0.45 for Ora** and **4.46 ± 0.42 for Unsloth**. Lower is better. Blazer scored worst on this sample, though the reported uncertainties overlap. This small check and the ID failures are reasons to keep the candidate experimental.

[SHA-256 for both output shards](sha256.txt)

## Try the local model

```sh
./blazer chat --model .cache/models/Qwen4-35B-A3B-Blazer-00001-of-00002.gguf --auto --explain
./blazer chat --model .cache/models/Qwen4-35B-A3B-Blazer-00001-of-00002.gguf --auto
```

The existing `qwen4-35b` CLI alias points to a different checkpoint. Use the explicit first shard path. For the smallest smoke test on this M4, we used 1,024 tokens, 1,536 MiB of expert cache, a 512-token batch and Q8 KV. The answer to 17 + 26 was 43. After removing the temporary BF16 shards, we repeated the check with the following command. The planner used a batch of 32. The [worker log](smoke.txt) records 3.38 GB of direct SSD reads. A two-digit answer cannot measure sustained generation speed.

```sh
./blazer run "Return just the number. What is 17 plus 26?" \
    --model .cache/models/Qwen4-35B-A3B-Blazer-00001-of-00002.gguf \
    --auto --tokens 12 --stats --device metal --context 1024 \
    --moe-cache-mib 1536 --ssd-experts --cache-type-k q8_0 --cache-type-v q8_0
```

## Reproduce from pinned files

Use the native Mac build and the Hugging Face CLI. The source downloads can exceed 107 GB on an empty cache. Leave at least 140 GB free before starting. These commands write a new local derivative. The source and output paths must stay distinct.

```sh
set -eu
q=research/blazer-quant
d=.cache/quant/35b
p=.cache/quant/q4-publishers
sh "$q/build.sh"
sh "$q/qwen4/build.sh"
python3 "$q/qwen4/fetch.py"
python3 "$q/qwen4/source.py"
mkdir "$d/scales"
for part in 1 2; do
    .cache/quant/fit "$d"/Qwen4*BF16-0000"$part"-of*.gguf "$part" "$d/imatrix_unsloth.gguf_file" \
        "$p"/Qwen4*Ora*00001*.gguf "$p"/Qwen4*UD*00001*.gguf "$d/scales" > "$d/part$part.txt"
done
sh "$q/qwen4/export.sh" "$d"
sh "$q/qwen4/compare.sh" chats
sh "$q/qwen4/compare.sh" ppl
```

Use fresh output directories for comparisons. A fresh profile can change the choice of kernels. To audit the archived decision without weights, copy the [scores](scores.txt) and [profile](profile.json) to a temporary directory and replay the allocator.

```sh
q=research/blazer-quant
d=$(mktemp -d)
cp "$q/qwen4/"part*.txt "$d/"
node "$q/qwen4/plan.mjs" "$d" score
node "$q/hardware/select.mjs" "$d/scores.txt" 9436135424 "$q/qwen4/profile.json" "Apple M4" "$d/selection.json" > "$d/types.txt"
node "$q/qwen4/plan.mjs" "$d" plan
cmp "$d/plan.txt" "$q/qwen4/plan.txt"
```
