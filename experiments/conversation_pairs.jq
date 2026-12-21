# Read rows in request order from paired-q4.jsonl.
def median: sort | length as $n | (.[($n-1)/2|floor] + .[$n/2|floor])/2;
if length==0 or length%16!=0 then error("Need whole two-round blocks") else . end |
[range(0;length;2) as $i | .[$i:$i+2] as $pair |
  ($pair|sort_by(.arm)) as [$n,$s] |
  if $n.arm!="native-q4" or $s.arm!="stock-q4" or $s.task!=$n.task or $s.round!=$n.round or
    $n.sha256!=$s.sha256 or $n.output_tokens!=$s.output_tokens or $n.prompt_tokens!=$s.prompt_tokens
  then error("Unpaired request or different answer") else
    {task:$s.task,round:$s.round,first:$pair[0].arm,
     time_pct:(100*($n.ms/$s.ms-1)),decode_pct:(100*($n.decode_tps/$s.decode_tps-1)),
     first_text_pct:(100*($n.ttft_ms/$s.ttft_ms-1))} end] |
if group_by(.task) | any((map(select(.first=="stock-q4"))|length)*2 != length)
then error("Unbalanced request order") else
  {n:length, native_wins:(map(select(.time_pct<0))|length),
   time_pct:(map(.time_pct)|median), decode_pct:(map(.decode_pct)|median),
   first_text_pct:(map(.first_text_pct)|median), pairs:.}
end
