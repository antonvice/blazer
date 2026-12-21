# M4 inference autoresearch

Reduce the time to answer a fresh prompt and the physical memory needed by a running batch-one engine. Start with the pinned Qwen3.5-0.8B Q4_K_M. Preserve full-vocabulary logits, greedy continuations, and recurrent snapshots on the same backend. The project builds on a pinned llama.cpp distribution. An identical unmodified build is the numerical reference.

Karpathy's autoresearch separates the code an agent changes from the experiment that judges it. Here an evaluation uses fixed token counts because implementation speed is the quantity being measured. [Original experimental protocol](https://github.com/karpathy/autoresearch/blob/master/program.md)

## Experiment loop

1. Read the latest [ledger](research/experiments.tsv), the selected trial's manifest and its raw paired samples. Pick one hypothesis about a measured cost. For the first trial the candidate includes earlier work and the manifest lists the complete integrated build.
2. Change the relevant engine source. Use a single specialized Mojo operation when the dimensions justify it. For assembly, examine the generated instructions and register spills first. Compare each candidate against the incumbent using identical inputs. Keep an otherwise slower microkernel out of the runtime.
3. Build with `./engine/build.sh`. The initial setup also needs the reference build and checkpoints described in the [README](../README.md). Compile the Darwin memory-counter reader once with `c++ -O2 experiments/footprint.cpp -o .cache/obj/footprint`.
4. Give each trial a unique name and one sentence describing the hypothesis. A CPU example follows. Pass `--device MTL0` for Metal. Weight caching is available on Apple Silicon CPU.

   ```sh
   python3 experiments/research.py my-trial 'A four-row tile reduces repeated vector loads.' --weight-cache
   ```

5. Inspect the decision, all six pairs, and any failing reference capture. A kept candidate becomes the next incumbent for that device. The binary lives under `.cache/research` and its source snapshot, digests, measurements, and decision live under `results/research`. The experiment leaves working files in place. For a discarded candidate, undo only the edit made for that experiment, or start the next candidate from the incumbent's source snapshot.
6. Repeat. Compare promising changes on held-out input lengths and other supported quantizations. Log the first cache build separately from warm cache hits. Changes to workloads or validation rules start a new series with a newly measured baseline.

## Fixed evaluation

Six independent pairs reverse both launch order and prompt order on alternating rounds. Each fresh server warms up, processes 128 and 1,024 real prompt tokens separately, and greedily generates exactly 64 tokens for each. Prompt caching is off. Each pair must agree on input and output IDs. The primary speed metric is the total client-observed request time for both lengths, excluding server startup. Individual prompt and decode rates, startup time, resident bytes, and macOS physical footprint are recorded. Peak physical footprint includes the process lifetime from launch. File-backed pages also occupy system cache and disk.

A speed result needs at least a 3% median paired latency improvement, a win in five of six pairs, and at most 2% median peak-memory growth. A memory result needs at least an 8% median peak reduction, a win in five of six pairs, and at most 3% median latency growth. These are engineering thresholds. Inspect run-to-run spread before making a broader performance claim.

Promotion also requires byte-identical full logits, token output, and saved recurrent state on a separate prompt across three 0.8B quantizations on CPU and Metal, Qwen3.5-4B CPU, and SmolLM2 CPU. An error leaves the incumbent in place. Keep the benchmark, model, token counts, and reference fixed within a series.

## Repeating the recorded M4 experiments

The following checks use the frozen `mapped-repack` and `q6-head` binaries from this series. They acquire the benchmark lock and run locally. The six-pair confirmation compares the accepted build directly with pristine llama.cpp. The three-way holdout rotates every server order. The warm decode test keeps the servers loaded and sends one request at a time. All three compare generated IDs.

```sh
python3 experiments/confirm_cpu.py
python3 experiments/decode_holdout.py
python3 experiments/warm_decode.py
python3 experiments/holdout_plot.py
```

The [report](efficiency/REPORT.md) includes the discarded candidate, repeat conditions, numeric checks and paired timings. The Q4_K matrix-matrix kernel led the CPU prefill profile. A 32 KiB weight-panel experiment won three of six complete-request pairs, with a median latency change of −0.4%. The release kept the existing kernel. [Prefill decision](mac-release/prefill-decision.json) · [Paired measurements](research/q4-prefill-panel/result.json)
