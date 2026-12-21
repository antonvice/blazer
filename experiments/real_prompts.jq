# jq -s -f experiments/real_prompts.jq results/4b-draft/requests.jsonl
def median: sort | length as $n | (.[($n-1)/2|floor] + .[$n/2|floor]) / 2;
def compare($arm):
  group_by(.round) | map(
    (map(select(.arm == $arm))[0].seconds) /
    (map(select(.arm == "mojo"))[0].seconds)
  ) | {median_speedup:median, wins:map(select(. > 1))|length, ratios:.};
def per_arm:
  group_by(.arm) | map({
    key:.[0].arm, value:{
      seconds:map(.seconds)|median,
      prompt_ms:map(.timings.prompt_ms)|median,
      decode_ms:map(.timings.predicted_ms)|median,
      decode_share:map(.timings.predicted_ms/(1000*.seconds))|median,
      decode_tps:map(.timings.predicted_per_second)|median,
      proposed:map(.timings.draft_n // 0)|add,
      accepted:map(.timings.draft_n_accepted // 0)|add
    }
  }) | from_entries;
(if any(.arm == "matched") then ["matched","mojo","previous"]
 else ["before","lookup","mojo","stock"] end) as $arms |
($arms|length) as $n |
if (length != $n*$n*$n or (group_by(.task) | length != $n) or
    (group_by(.task) | any((map(.round)|unique) != [range(1;$n+1)] or
        (group_by(.round) | any((map(.arm)|sort) != $arms)) or
        (map([.prompt,.tokens,.content])|unique|length) != 1)) or
    any(.stop_type != "eos" or .timings.cache_n != 0 or .timings.predicted_n != (.tokens|length)))
then error("Check paired coverage, cache hits, stops and greedy parity") else
  group_by(.task) | map({
    key:.[0].task, value:{
      inputs:.[0].timings.prompt_n, outputs:.[0].timings.predicted_n,
      medians:per_arm
    } + (if $n == 4 then {vs_stock:compare("stock"), vs_before:compare("before"), vs_lookup:compare("lookup")}
         else {vs_previous:compare("previous"), vs_matched:compare("matched")} end)
  }) | from_entries
end
