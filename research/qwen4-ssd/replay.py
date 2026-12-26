"""Screen read-ahead rules on completed development traces using the pinned cache simulator."""
from collections import Counter, defaultdict, deque
import runpy
import sys

sim = runpy.run_path('.cache/native/llama-src/scripts/moe-cache-tune.py')
_, k, groups, trace = sim['read_trace'](sys.argv[1])
layer = {}
for g in groups:
    slots = sim['n_slots_of'](g, 6144, 0, k)
    cache = sim['ClassLRU'](g.layers, g.n_expert, slots)
    for il, owner in g.layers.items():
        assert owner == il
        layer[il] = cache, g.expert_bytes

history = defaultdict(lambda: deque(maxlen=128))
cases = []
previous = ()
old_il = -1
request = -1
total_bytes = 0
for ix, (il, n, ids) in enumerate(trace):
    if il == 0 and len(ids) == k*32:
        request += 1
    c, size = layer[il]
    misses, _ = c.plan(il, ids, n, 0, lambda _: 0)
    total_bytes += size * misses
    if il == old_il+1 and len(previous) == len(ids) and il:
        history[old_il].extend((set(previous[p:p+k]),ids[p:p+k]) for p in range(0,len(ids),k))
    old_il,previous = il,ids
    if request < 0 or len(ids)!=k or ix+1>=len(trace) or trace[ix+1][0]!=il+1:
        continue
    c, size = layer[il+1]
    actual = trace[ix+1][2]
    votes, top, support, total = Counter(), 0, Counter(), 0
    for query, following in history[il]:
        shared = len(query.intersection(ids))
        if shared<2 or shared*3<k:
            continue
        top = max(top,shared)
        total += shared**3
        for e in following:
            votes[e] += shared**3
            support[e] += 1
    def score(e):
        key=(il+1)*c.n_expert+e
        return votes[e]+c.crf[key]/(1+c.clock[il+1]-c.last_use[key])
    candidates = [e for e in sorted(votes) if c.slot_map[il+1][e]>=c.n_slots]
    if candidates:
        e=max(candidates,key=score)
        cases.append((request,top,support[e],votes[e]/total,e in actual,size))
print('Replayed demand payload',total_bytes)
print('overlap support vote_fraction issued hits precision useful_MiB wasted_MiB')
for overlap in [3,4,5,6,7]:
    for need in [1,2]:
        for pct in [1/3, 0.5, 0.75]:
            results=[(ok,n) for _,m,s,r,ok,n in cases if m>=overlap and s>=need and r>=pct]
            if results:
                use=sum(n for ok,n in results if ok)
                waste=sum(n for ok,n in results if not ok)
                print(overlap, need, round(pct,2),len(results),sum(ok for ok,n in results),round(use/(use+waste),3),round(use/2**20),round(waste/2**20))
