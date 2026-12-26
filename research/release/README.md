# Blazer 0.2 · Mac release checks

[Release criteria](../../ROADMAP.md#release-checks) · [Comparison design](../blazer/v0.2.md#the-next-comparison) · [Quant experiments](../blazer-quant/README.md)

## First M4 run

Apple M4, 32 GiB. We rebuilt the native targets and verified cached files against the SHA-256 pins in [models.json](../../engine/models.json). A separate embedding service remained open. These are functional checks. The controlled comparisons below still require an isolated machine.

- **4B chat** · `run` returned 42 for 17 + 25. In plain mode `/regen` repeated the answer with 20 tokens reused, `/clear` cleared history and `/read` retrieved LIME-462 from a text file.
- **35B placement** · The [plan excerpt](terminal.svg) and [backend report](35b-smoke.log) agreed on the 4,096-token window, 512-token microbatch, Q8 KV and a 7,935 MiB expert cache under a 12,288 MiB planning budget. The model returned 42. First backend text took 3.32 s. A two-digit reply cannot measure sustained throughput. The recorded peak process footprint was 8,456 MiB.
- **4B API** · [Raw session results](sessions-4b.json). The overlapping clients stayed isolated. Cancellation was acknowledged and a fresh request succeeded. A 1,023-token prompt plus one reply token fit. One additional input or reply token was rejected. The ten five-turn coding fixtures and ten edited first turns produced exactly the same text with reuse and with a fresh evaluation. All 40 follow-ups reused tokens. The median warm time was 0.82 s versus 1.75 s fresh, always in that order.
- **35B API** · [One five-turn session plus an edit](sessions-35b.json) with a 12 GiB planning cap. The 1,024-token slot used an 8,738 MiB expert budget and 32-token microbatches. Cancellation, overlap, isolation, boundaries and all six fresh versus cached checks passed. **0/6 exact answers**. The initial response started a long explanation and hit the reply cap. The other five gave the right numbers wrapped in Markdown bold despite the digits-only request. This is one session, so the score cannot be compared with the full 4B panel.
- **Quality check failed** · The 4B model got 36/50 regular turns and 7/10 edits exactly right. The script exits with a failure after saving the results. Reuse preserved the mistakes. The first run recorded pass flags. New runs also save the generated fixture answers.

Run from the checkout root. The mock always emits the words “one” and “two”. Its timings have no inference meaning.

## Without loading a model

With the pinned native libraries and Mojo environment already installed, test the CLI separately so the existing installation stays intact. Use a recent Node with built-in fetch and Python 3.12.

```sh
mkdir -p .cache/release
sh engine/build_cli.sh .cache/release/blazer
export QWEN_CLI="$PWD/.cache/release/blazer"
"$QWEN_CLI" "$PWD" --help
python3 experiments/test_model_files.py
python3 experiments/test_v02.py
bash experiments/test_local_models.sh
unset QWEN_CLI
c++ -O1 research/qwen4-ssd/memory.cpp -o .cache/release/memory
node research/release/bench.mjs
node research/release/bench.mjs --self-test
```

The launcher tests use fixtures, a fake worker and a pseudo-terminal. The benchmark checks the [30 scripted prompts](chats.json) for exact repeats within the panel and against the preceding scheduler panel. It makes no claim of collecting user traffic. The self-test uses a [loopback stub](stub.mjs). No weights, training or remote endpoints are involved.

## When the Mac is free

Start from a clean checkout using the [build instructions](../../README.md#build-and-reproduce-on-the-mac). Record the chip, macOS, power mode, commit, dirty changes, model revisions and file hashes. Review model licenses at the pinned sources before redistribution. The backend is a patched fork of llama.cpp. No weights or release binaries are distributed by this test.

```sh
JOBS=1 ./engine/build.sh --native
./blazer fetch qwen3.5-4b
./blazer fetch qwen4-35b
./blazer run qwen3.5-4b "Return only 17 plus 25 as digits."
./blazer chat qwen4-35b --context 4096 --explain
./blazer chat qwen4-35b --context 4096 --stats
```

Try `/read README.md`, a question, `/regen`, `/clear` and `/exit`. Repeat for 4B. Try an oversized file, clear it and recover with a small question. Check output redirected to a file. Compare the preview with the fitted context, KV, expert cache and microbatch on stderr under the same memory conditions. Repeat under explicit budgets. Save logs locally and review for private text before sharing.

```sh
python3 experiments/mac_sessions.py --native --model qwen3.5-4b --output .cache/release/4b
python3 experiments/mac_sessions.py --native --model qwen4-35b --memory-mib 12288 --sessions 1 --output .cache/release/35b
```

The 1,024-token boundary suite sends token IDs. It tests the reply reservation, overlap, cancellation and recovery. The default ten five-turn arithmetic code fixtures change an early constant and compare cached and fresh completions. The second command above is a one-session smoke test. Omit `--sessions 1` for the full panel. Both commands currently report exact answer failures on the tested models. These are correctness checks. They always run warm first. Do separate counterbalanced timing trials for any reuse speed claim. Investigate differences with forced tokens, logits and recurrent state before attributing them to caching.

## Matched requests

Use **one model process at a time**. The runner checks for llama-cli and llama-server. Check for other training or inference work separately. It never stops unrelated processes. Leave the Mac idle, stop on critical pressure, and keep failed trials. Use only local servers that remain in the launched process and bind to loopback. The runner supplies a free port.

```sh
node research/release/bench.mjs --run auto ./blazer serve qwen4-35b --context 4096
node research/release/bench.mjs --run fixed ./blazer serve qwen4-35b --context 4096 --moe-cache-mib 4096 --ssd-experts
```

The second command pins only the cache size and read path. Repeat with 8 GiB only if safe. For a fully fixed plan use a GGUF path and explicit KV, cache, fit and batch settings. Tune upstream on **separate** development prompts. Use the [upstream build and controls](../blazer/v0.2.md) and a matching template, reasoning setting, precision, memory allowance and real token counts. Pass its absolute binary path and frozen flags after `--run upstream`. Do not pass a port or host. Repeat in reverse engine order. Never use the output of the first order to retune the candidate.

For documents, prepare the [existing documentation excerpts](../affine-long/REPRODUCE.md) using the input generator. Confirm the source manifest. The filename token count is approximate for other tokenizers. Leave reply room and record actual prompt counts.

```sh
node research/release/bench.mjs --docs auto-docs ./blazer serve qwen4-35b --context 18432
```

Each launch prints a unique directory under `.cache/release`. Preserve `args.json`, `load.json`, `requests.jsonl` and any stderr log. The log may contain paths or text. The request file stores hashes and counters. First text is measured from HTTP submission to the first nonempty content chunk. Decode rate estimates tokens after the first over the remaining content interval. Verify reasoning is off and inspect early stops. Report actual lengths beside each cap. Process footprint, RSS and process read bytes are sampled about every 25 ms. System pressure and swap are sampled about once a second. Swap includes other applications. Short peaks may be missed.

Compare only complete 30-chat trials. Give the candidate first in each pair, regardless of launch order.

```sh
node research/release/compare.mjs "$AUTO_A" "$REFERENCE_A" "$AUTO_B" "$REFERENCE_B"
```

The [comparison](compare.mjs) averages log time ratios for each prompt across orders and resamples the 30 prompts 10,000 times. It reports paired geometric mean time saved with a percentile interval. Equal output hashes establish identical content only. Inspect correctness, budget, peak memory, pressure, swap and missed deadlines before publishing. The document test checks the names of both libraries. Grade the explanations separately. Keep diagnostics such as `--expert-stats` off for timing. The `blazer-readback` counters include outstanding GPU work and cannot by themselves establish a potential speedup.
