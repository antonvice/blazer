def median: sort | length as $n | (.[($n-1)/2|floor] + .[$n/2|floor]) / 2;
def paired($before; $after):
  group_by(.round) | map(
    INDEX(.arm) as $row | $row[$after] as $a | $row[$before] as $b |
    {ratio:($a.seconds/$b.seconds), prompt_delta_ms:($a.timings.prompt_ms-$b.timings.prompt_ms),
     generation_delta_ms:($a.timings.predicted_ms-$b.timings.predicted_ms),
     generation_ratio:($a.timings.predicted_ms/$b.timings.predicted_ms)}
  ) | {wins:map(select(.ratio < 1))|length, time_change_pct:((map(.ratio)|median)-1)*100,
       generation_change_pct:((map(.generation_ratio)|median)-1)*100,
       prompt_delta_ms:map(.prompt_delta_ms)|median,
       generation_delta_ms:map(.generation_delta_ms)|median, pairs:.};
if (map(.task)|unique) != ["backup","config","extract","note"] or
   any(.stop_type!="eos" or .timings.cache_n!=0 or .timings.prompt_n!=(.prompt|length)
       or .timings.predicted_n!=(.tokens|length) or .seconds<=0 or .timings.predicted_ms<=0) or
   (group_by(.task) | any((map(.round)|unique)!=[1,2,3,4,5,6] or
        (group_by(.round) | any((map(.arm)|sort)!=["bounded","matched","mojo"])) or
        (map([.prompt,.tokens,.content])|unique|length)!=1))
then error("Missing pairs, cache reuse, incomplete output or greedy mismatch") else
  group_by(.task) | map({key:.[0].task, value:{
    medians:(group_by(.arm) | map({key:.[0].arm,value:{
      seconds:map(.seconds)|median, prompt_ms:map(.timings.prompt_ms)|median,
      generation_ms:map(.timings.predicted_ms)|median,
      accepted:map(.timings.draft_n_accepted)|median, proposed:map(.timings.draft_n)|median}})|from_entries),
    original_vs_builtin:paired("matched";"mojo"),
    bounded_vs_original:paired("mojo";"bounded"), bounded_vs_builtin:paired("matched";"bounded")
  }}) | from_entries
end
