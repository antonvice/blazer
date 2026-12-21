# Uzu contribution experiments on Apple M4

**Hold the performance PR.** The current decoder already performs well with four rows. A smaller convolution workspace passed the numerical checks but gave no measurable process memory benefit in the matched server trial. Nothing was published or changed in the user's installed Uzu.

[Experiment patch](conv-scratch.patch) · [Reproduction](REPRODUCE.md) · [CPU tests](cpu-tests.txt) · [First run](requests.jsonl) · [Reverse order](reverse.jsonl) · [Analysis](analyze.mjs)

![Paired changes for every chat and launch order](paired.svg)

## What changed

The [DeltaNet prefill code on main](https://github.com/trymirai/uzu/blob/a7f4062c007b1555d3096a3d03311beb34f7e6f6/crates/uzu-engine/src/encodable_block/mixer/delta_net.rs#L504-L535) asks for 16 tiles of convolution history. The kernels dispatch only the tiles needed. The local patch uses the same ceiling division to size that buffer, then releases it after the scan so the pool can reuse it. The one-token update path stays untouched.

The split Mirai 4B-S model uses 8,192 channels and three FP32 history entries per channel. Each tile takes 96 KiB. A 24-token request needs two tiles, reducing the request from 1,536 to 192 KiB, or 87.5%. This saving applies to one temporary allocation. Uzu's [scratch pool](https://github.com/trymirai/uzu/blob/a7f4062c007b1555d3096a3d03311beb34f7e6f6/crates/uzu-engine/src/backends/common/allocator/pool.rs) rounds to powers of two and retains pages in separate size classes. Reuse across layers and bucket changes make process memory hard to predict from one allocation.

The patch applies to main at a7f4062 and to 0.7.5 at b5f88d1. All nine selected DeltaNet CPU tests passed on main, including 16, 17 and 257-token kernel cases. The convolution test compares BF16 outputs and state with a token-by-token reference. These kernel tests already allocate the exact tile count. The end-to-end check below exercises the changed caller.

## Matched server result

Xcode 26.6 on macOS 26.6.2 supports Metal 4.0. The current main build requires Metal 4.1, including synchronization operations unavailable here. Full Metal tests used two from-source release builds of Uzu 0.7.5 with identical flags. Eight launches in opposite orders ran serially with the same split Qwen3.5-4B-S weights. Each ran a warmup and four public OpenAssistant prompts of 19, 24, 33 and 75 tokens. Greedy output capped at 32 tokens. No prefix hits.

| Median | Stock | Scratch patch |
|---|---:|---:|
| Loopback request | 2.335 s | 2.541 s |
| Backend first token | 290 ms | 340 ms |
| Decode | 17.9 tok/s | 15.6 tok/s |
| Physical footprint after reply | 2,996.2 MB | 2,997.0 MB |
| Resident size | 2,922.3 MB | 2,923.0 MB |

All 16 pairs had identical text bytes and token counts. The patch was faster in 3/16 and reduced physical footprint in 5/16. Within pairs, median time increased 7.29% and median footprint increased 0.007%. With only four unique prompts and large timing swings, this is a reason to withhold the change. The measurements cannot attribute a decode regression to code that runs only during prefill.

## Does our eight-row optimization transfer?

The [current main shader](https://github.com/trymirai/uzu/blob/a7f4062c007b1555d3096a3d03311beb34f7e6f6/crates/uzu-engine/src/backends/metal/kernel/matmul/gemm/gemm_trellis_decode.metal) compiled in isolation on Metal 4.0. We replayed all 129 real packed matrices with synthetic INT8 input, once per sweep. All 1,380,352 BF16 outputs per sweep matched the four-row reference byte for byte. Two warmups, then all six possible orders four times. [Final measurements](rows.jsonl) · [Early four/eight screen](screen.jsonl) · [Three-way screen during compilation](rows-under-load.jsonl)

| Rows per SIMD group | Median sweep | Wins vs four | Paired time saved |
|---|---:|---:|---:|
| 2 | 49.41 ms | 10/24 | −1.67% |
| 4 | 46.93 ms | Reference | — |
| 8 | 49.38 ms | 9/24 | −0.74% |

These are isolated projection timings. No change to the release decoder is warranted by this sample.

## A better contribution target

The [previous 30-chat comparison](../v0.01/README.md) measured two different runtimes using the same converted checkpoint. Our Mojo worker saved 8.17% median paired request time and had a 47.24% lower macOS physical footprint. Resident sizes were close. Uzu reached its first token faster inside the backend. Those differences cannot be attributed to one transferable patch.

The [split conversion](../../experiments/uzu_table.cpp) added a 1,271,398,400-byte dense BF16 input table for compatibility. The [lab worker](../../experiments/trellis.mm) reads individual 5,120-byte rows from the mapped file. Uzu's ordinary decode keeps the next token on the GPU. A CPU row fetch could introduce a synchronization stall every token. I checked the original safetensors metadata. Its tied embedding is QtipGaussianSpec with input_output layout and KroneckerSpec in output mode. The [current embedding loader](https://github.com/trymirai/uzu/blob/a7f4062c007b1555d3096a3d03311beb34f7e6f6/crates/uzu-engine/src/encodable_block/embedding_table.rs#L198-L227) handles the Hadamard hybrid and rejects the other hybrid forms in that branch. This is a source-level finding. A promising contribution would be a GPU row lookup from the packed readout, including the inverse rotation, and support for that tied format in the loader. Validate embedding error, greedy tokens, startup memory, warm requests and longer conversations. The size of the converted table is specific to this checkpoint conversion.
