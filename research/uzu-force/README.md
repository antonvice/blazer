# Packed Mojo decode on Apple M4

**Decision.** Enable four-row Mojo decode and GPU prefill for `./qwen mirai` on the tested M4. Keep split SME experimental. On 30 fresh questions the new engine finished ahead of our previous build every time. **Stock Uzu still won 18 of 30 full requests.** The main deficit was the wait for the first token.

[Protocol](protocol.md) · [Reproduce](REPRODUCE.md) · [Raw measurements](chats.jsonl) · [Statistics](stats.json) · [Checks](checks.json) · [Builds](binaries.sha256)

![Response timings by output cap](overview.png)

## What changed for a user

The model was [Mirai Qwen3.5-4B-S](../uzu/weights.sha256) with the same converted trellis weights in every arm. The Mac has a 10-core M4 and 32 GiB of unified memory. The command still accepts one prompt and a maximum of 1,024 combined tokens. Other devices and the GGUF server are outside this test.

```sh
./qwen mirai "Explain why the sky is blue in plain English." 128
```

| Primary set | Previous engine | Packed Mojo | Stock Uzu 0.7.5 |
|---|---:|---:|---:|
| Median time to first token | 1,469 ms | 1,748 ms | 185 ms |
| Median decode | 8.60 tok/s | 15.88 tok/s | 14.49 tok/s |
| Median full HTTP time | 28.10 s | 15.20 s | 15.55 s |
| Total tokens reported | 7,754 | 7,768 | 7,772 |

For promotion we measured **each question against itself**. Taking separate engine medians can select different questions and reverse the apparent winner. Positive changes mean the new engine saved time or delivered more tokens per second.

| Paired comparison | Wins | Median change | 95% interval |
|---|---:|---:|---:|
| Full request vs previous | 30/30 | +40.7% | +36.2 to +43.9% |
| Same reported length vs previous | 27/27 | +40.8% | +37.2 to +44.0% |
| Decode rate vs previous | 30/30 | +78.6% | +68.3 to +88.9% |
| First token vs previous | 12/30 | −12.4% | −40.0 to +25.2% |
| Full request vs Uzu | 12/30 | −4.0% | −13.6 to +3.2% |
| Same reported length vs Uzu | 11/26 | −2.1% | −14.1 to +3.7% |
| Identical reply bytes vs Uzu | 10/27 | −5.2% | −13.7 to +3.0% |
| Decode rate vs Uzu | 20/30 | +4.5% | −0.2 to +11.8% |
| First token vs Uzu | 0/30 | −721.4% | −870.6 to −447.6% |

The previous build used expanded two-row Mojo, INT8 attention and serial SME. Numerical corrections, packed decoding and GPU prefill changed together. Only three previous replies were byte-identical to the new replies. The paired gain measures the complete change. The separate controlled kernel trials below isolate decode on identical generated tokens.

Against Uzu the 128-token cap lost 8/10 requests, with a median time penalty of 14.3%. At 256 and 512 the new engine won five each, with median time changes of −0.9% and +0.9% saved. There is no reliable 10% lead.

![Time saved on each question and the observed response lengths](pairs.png)

## Test design and limits

The [manifest](sources.json) fixes 30 human-authored OpenAssistant validation roots across nine languages. Inputs ranged from 17 to 112 tokens. We excluded previous experiment IDs and text hashes. Model training exposure is unknown. Each of the six running orders occurred five times. The three engines were loaded together. We sent sequential, warm, blocking HTTP requests over loopback with greedy decoding, thinking off and zero cached prompt tokens in the [stock log](server.log). This excludes startup. The two lab workers received identical prompt IDs. Uzu reported matching input counts. Counts alone cannot establish its input IDs.

Full time includes reading the response body. First token is backend time, with Uzu rounded to 10 ms. Decode is (reported tokens − 1) divided by client seconds after the first token. Uzu increments output count before checking the stop token. Our worker excludes the stop token. That accounts for the four one-token gaps on identical text. The 27 byte matches and [three trailing whitespace differences](trimmed.json) are distinct from forced-token parity. Whitespace inspection was a follow-up and changed no scores.

The primary set retains all early stops. Rows 1922 and 149 fell below 128 tokens. The preselected reserves 782 and 53 give a second view of 30 replies per engine at 128–512 tokens. On that set, packed Mojo saved 40.9% against our old engine (30/30) and took 5.5% longer against Uzu (11/30 wins).

Intervals resample whole paired questions 10,000 times with a fixed seed. There was one timed request per engine per question. The intervals capture question variation and cannot account for all background activity. One-minute load readings ranged from 1.6 to 121.9. Savings against our old engine were 41.6% in the first half and 39.3% in the second. Against Uzu they were −0.4% and −7.2%. Running first, second and last gave +5.6%, −9.5% and −10.3% against Uzu. This order sensitivity makes a close result especially uncertain.

## Why first-token latency needs a separate test

The [system sample](vm.csv) recorded 29,651 page swap-ins and 68,020 swap-outs in six minutes during the holdout. These counters cover every process on the Mac. We ran a separate [residency test](resident/summary.json) with the same six known questions, 16 tokens each, two rounds per condition. The packed and Uzu workers ran alone as a pair, then with the old engine exercised before each pair, then with the old engine again, then alone as a pair. The two scored engines alternated within each round.

| Median | Packed + Uzu | Packed + Uzu + old worker |
|---|---:|---:|
| Packed first token | 661 ms | 1,796 ms |
| Stock first token | 365 ms | 475 ms |
| Packed full request | 1.80 s | 3.17 s |
| Stock full request | 1.79 s | 2.25 s |

Dropping the previous process was associated with a 1.13 s smaller wait for the first token on our worker. Uzu still had the shorter wait. The test changes both memory pressure and the time between uses. It cannot assign a precise cost to paging or predict single-engine latency on an idle Mac. It is separate from the primary 30. A useful next experiment would keep one copy of the large weights resident and measure packed prefill against the current expanded prefill.

## Whole-model parity

The [replay](../../experiments/trellis_force.mm) receives the reference's actual prompt and one actual next input ID per decode step. It records its own prediction but never feeds it back. A separate instrumented build of [Uzu 0.7.5](https://github.com/trymirai/uzu/tree/b5f88d15920063dbfc3230415877550fd22b37b2) supplied the reference tensors. All eight instrumented replies matched archived stock release hashes [on these prompts](reference.json). Only the vendor executable supplied scored Uzu timings.

Before the fixes, **66 of 68** [checkpoints](before.jsonl) had errors in convolution history, recurrent state and logits. Just three of 64 predicted tokens differed. On guitar, step 1, a [single BF16 value](first.jsonl) in layer 18, channel 2810 changed from reference bits 15787 to 15788. The first state discrepancy came two layers later. Already 227,619 logits differed and the next prediction still agreed.

Two fixes mattered. Prefill now selects scaling order from the full prompt length and projection width, including a one-token final tile. Decode preserves the order of FP32 multiplication in the recurrent output gate through one BF16 rounding. With Uzu inputs and preceding state on 144 isolated updates, the old kernel had seven differing BF16 outputs and the candidate had zero. Both had zero differing state tensors in isolation. See [the isolated test](../../experiments/trellis_delta.mm) and [output](delta.txt).

The packed run includes six 16-token replies, one 128-token reply and one 512-token reply. Each prompt contributes a post-prefill checkpoint and every consumed decode step. Final steps include a logit comparison without another sampled choice. Across [231 checkpoints](packed-force.jsonl) and [513 more](extended.jsonl), we checked all 24 recurrent layers at every step.

| Compared values | Count | Differing |
|---|---:|---:|
| FP32 convolution history | 438,829,056 | 0 |
| FP32 recurrent state | 9,361,686,528 | 0 |
| BF16 logits over all 248,320 entries | 184,750,080 | 0 |
| Next-token choices with a reference ID | 736 | 0 |

All 744 argmaxes agreed. The [rebuilt worker](installed.sha256) reproduced both per-step files byte for byte. The [CLI](cli.txt) and [limits test](limits.json) also passed. The latter exercises the last two slots of the 1,024-token budget and checks split SME against GPU-only prefill at lengths 16, 17, 32, 33 and 65. The [trace digests](trace-hashes.json) identify the original temporary buffers, which were discarded after verification.

These are numeric comparisons at the reference precision. They cover the recorded sequences through position 546. They cannot certify every possible input, pre-rounding FP32 logits or the private internals of the release executable.

## Kernel experiments

![Kernel and hybrid execution trials](kernels.png)

The [Mojo kernel](../../experiments/qtip.mojo) loads 16 activation bytes once per lane and shares them across four output rows. It extracts overlapping states from a pair of 32-bit words, using shifts and masks for indexing. The 4-wide format shares the alignment shift across a window. The connected 2-wide format already starts on 16-bit boundaries. Each packed byte becomes an exact half by setting the exponent and subtracting 1,078, including the codebook bias of 54. Products accumulate in FP32. All variants passed [1,380,352 projection outputs](dots.json) against ARM SDOT across 129 matrices with 516 scalar cross-checks.

| Calibration kernel | ms per decoded token | Complete request median | Wins vs expanded |
|---|---:|---:|---:|
| Expanded two-row | 104.42 | 1,406 ms | Control |
| Previous packed four-row | 259.60 | 2,281 ms | 0/6 |
| Streaming two-row | 70.74 | 1,011 ms | 6/6 |
| Streaming four-row | 60.19 | 1,039 ms | 6/6 |
| Four-row vector half | 52.88 | 859 ms | 6/6 |

On the 4-wide, 6-bit variant, [Mojo AIR](air.json) went from 1,248 to 999 static value definitions and from eight signed 64-bit divisions to zero. The peak number of live, locally defined values in the inner block fell from 32 to 25. This proxy counts vectors as one and omits cross-block liveness. Hardware instruction count, register allocation, spills and occupancy remain unmeasured. The signed four-row kernel had a lower proxy of ten but decoded more slowly. We used [complete trials](packed.jsonl) to select the kernel.

The implementation retains both packed weights for decode and expanded weights for prompt processing. The worker reported 6.87 GB of Metal allocations versus 5.57 GB previously. The old SME path also allocated CPU buffers. These figures exclude other host memory and do not measure peak resident memory.

## SME overlap

The [worker](../../experiments/trellis.mm) signals a Metal shared event when the quantized input is ready. An ARM SME callback computes the trailing gate/up rows while Metal computes the leading rows. This removes the host wait at each projection. The GPU still has to join both slices before SwiGLU. A wait remains at the end of each prompt tile.

The [profiling pass](spans.jsonl) isolated each GPU projection in a separate command buffer. All 32 buffer intervals overlapped CPU work at each split. At 4,608 of 18,432 rows, 86.7 of 113.0 ms of CPU work overlapped GPU intervals. This measures command-buffer overlap, without proving simultaneous instruction issue. Both [serial](serial-force.jsonl) and [split](async-force.jsonl) paths matched the reference on two prompts each.

Serial SME won 8/8 [four-token trials](overlap.jsonl) with expanded decoding. With packed decoding, [24-token confirmation](confirm.jsonl) changed the result. Both serial and split SME won only 3/8 requests against GPU-only prefill. Split SME took 1.6% longer at the paired median and serial SME took 10.5% longer. Neither passed. To experiment, enable `LAB_SME=1` on the JSON worker and supply `"sme":true,"cpu_rows":4608`. An omitted CPU row count selects the serial control.
