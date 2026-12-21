# jq -es -f experiments/conversation.jq OUT/*.jsonl
def median: sort | length as $n | (.[($n-1)/2|floor] + .[$n/2|floor]) / 2;
def metrics:
  {n:length, first_text_ms:map(.ttft_ms)|median, total_ms:map(.ms)|median,
   decode_tps:map(.decode_tps)|median, proposed:map(.timings.draft_n // 0)|add,
   accepted:map(.timings.draft_n_accepted // 0)|add};
if length==0 or any(.ms<=.ttft_ms or .ttft_ms<=0 or .decode_tps<=0 or
   .prompt_length_match!=true or .prompt_ids_match==false or
   (.timings.cache_n//0)!=0 or .text=="" or .output_tokens<2 or
   (.finish!="stop" and .finish!="length") or
   ((.arm|startswith("mtp")) and (.timings.draft_n//0)==0))
then error("Invalid, cached, mismatched or inactive MTP request") else . end |
if group_by(.arm)|any((map(.round)|unique)!=[range(1; (map(.round)|max)+1)] or
  (group_by(.round)|any((map(.task)|sort)!=($ARGS.named.tasks // ["dinner","explain","followup","writing"]))))
then error("Missing or duplicate samples") else . end |
. as $rows | group_by(.arm) | map(
  .[0].arm as $arm |
  (if $arm|endswith("-q4") then "stock-q4" else "stock-bf16" end) as $stock |
  ($rows|map(select(.arm==$stock))|group_by(.task)|map({key:.[0].task,value:map(.sha256)|unique})|from_entries) as $ref |
  {key:$arm,value:(metrics + {
    rounds:map(.round)|max, lengths:map(.output_tokens)|unique,
    stable:(group_by(.task)|all((map(.sha256)|unique|length)==1)),
    stock_reference:$stock,
    exact_text_matches:if ($ref|length)==($ARGS.named.tasks // ["dinner","explain","followup","writing"]|length) then
      map(select(. as $r|$ref[$r.task]==[$r.sha256]))|length else null end,
    mismatches:[.[]|select(. as $r|$ref[$r.task]!=null and $ref[$r.task]!=[$r.sha256])|{task,round}],
    tasks:(group_by(.task)|map({key:.[0].task,value:metrics})|from_entries)
  })}
) | from_entries
