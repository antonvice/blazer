# Why the two memory readings differ

On this 32 GiB M4 the [30-chat comparison](../uzu-decode/README.md) measured 3.004 GB of physical footprint for stock Uzu 0.7.5 and 1.580 GB for eight-row Mojo. Resident sizes were 2.922 and 2.884 GB. The [sampler](../../experiments/trellis_memory.c) measures the server process alone. Our separate Node bridge is excluded. See [Apple's explanation of clean mapped pages](https://developer.apple.com/videos/play/wwdc2018/416/).

The pinned 4B-S tensor `decoder.embedding.input_embedding.weights` has 248,320 rows of 2,560 BF16 values. Uzu's [dense matrix loader](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/uzu-engine/src/encodable_block/weight_matrix.rs#L109-L118) [reads the full tensor into a buffer](https://github.com/trymirai/uzu/blob/b5f88d15920063dbfc3230415877550fd22b37b2/crates/uzu-engine/src/safetensors.rs#L201-L216). Our [packed worker](../../experiments/trellis.mm#L538) reads the selected 5,120-byte rows from a read-only file mapping. Both still compute the output vocabulary projection.

## Controlled checks

- [Four separate launches](measured.json) in mapped, full, full, mapped order. Each generated the same eight and 24 tokens on the two fixed requests. Switching our worker to the full GPU table raised mean physical footprint by 1,271,940,704 bytes. The tensor is 1,271,398,400 bytes. This reproduces 89.3% of the previous cross-engine gap. The remaining roughly 153 MB is unattributed. The test build retained its source mapping, so its full-table RSS includes that mapping too.
- [Paired warm first-token measurements](timing.json) in one temporary Mojo worker, same 30 prompts, 15 per order. The full table remained allocated in both modes to isolate the lookup. The GPU lookup won 13/30 and saved a median −1.93% of backend latency (95% paired bootstrap interval −7.98% to +1.32%). This test cannot establish a cold-start or long-context effect.

[Reproduce](repeat.sh) after the [benchmark setup](../uzu-decode/REPRODUCE.md) with the installed source including the UTF-8 fix. Neither temporary worker replaces the CLI. The comparison does not measure a modified Uzu.
