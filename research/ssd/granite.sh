#!/bin/bash
# Fresh processes, one engine at a time. Keep OS caches intact.
set -euo pipefail
cd "$(dirname "$0")/../.."
model=.cache/moe-io/granite.gguf
echo "074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc  $model" | shasum -a 256 -c - >&2
out=$(mktemp -d .cache/moe-io/granite-XXXXXX)
echo "$out" >&2
kv=(--cache-type-k q8_0 --cache-type-v q8_0)
cache=("${kv[@]}" --fit on --moe-cache-mib 348 --expert-stats)
prompt="Give me three practical ways to keep a small room warm in winter."
echo "pass,mode,seconds,peak_bytes,max_rss_bytes,hits,misses,direct_payload_bytes,predicted_bytes,used_bytes,paused"
for pass in 1 2; do
    order="resident mapped ssd predict auto"
    if [[ $pass == 2 ]]; then order="auto predict ssd mapped resident"; fi
    for mode in $order; do
        case $mode in
            resident) flags=("${kv[@]}");;
            mapped) flags=("${cache[@]}");;
            ssd) flags=("${cache[@]}" --ssd-experts);;
            predict) flags=("${cache[@]}" --prefetch-experts 2);;
            auto) flags=(--memory-mib 1024 --expert-stats);;
        esac
        p="$out/$pass-$mode"
        LLAMA_MOE_CACHE_TRACE="$p.trace" /usr/bin/time -l ./blazer run --model "$model" --context 512 \
            --tokens 40 "$prompt" "${flags[@]}" > "$p.txt" 2> "$p.log"
        test -s "$p.txt"
        cmp "$out/1-resident.txt" "$p.txt"
        if [[ $mode != resident ]]; then
            test -s "$p.trace"
            cmp "$out/1-mapped.trace" "$p.trace"
        fi
        if [[ $mode != resident && $mode != mapped ]]; then grep -q 'direct_bytes=[1-9].*active=1' "$p.log"; fi
        awk -v mode="$mode" -v pass="$pass" '
            $2=="real" {secs=$1}
            /peak memory footprint/ {peak=$1}
            /maximum resident set size/ {rss=$1}
            /^blazer-/ {for(i=2;i<=NF;i++) {split($i,p,"="); a[p[1]]=p[2]}}
            END {
                if (!secs || !peak || !rss) exit 1
                OFS=","
                print pass,mode,secs,peak,rss,a["hits"],a["misses"],a["direct_bytes"],a["guessed_bytes"],a["used_bytes"],a["paused"]
            }
        ' "$p.log"
    done
done
shasum -a 256 "$out/1-resident.txt" "$out/1-mapped.trace" >&2
