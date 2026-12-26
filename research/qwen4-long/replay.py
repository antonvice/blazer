"""Compare expert payload with the previous policy on identical routes, without timing."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from screen import Cache, sim

def sizes(groups, k, records, rows, tuned):
    by_layer = {}
    for g in groups:
        cache = Cache(g.layers, g.n_expert, sim['n_slots_of'](g,8192,0,k))
        cache.floor, cache.CRF_HALF_LIFE = (8,64) if tuned else (0,128)
        cache.gain, cache.hist = 0, None
        for il,owner in g.layers.items():
            assert il==owner
            by_layer[il] = cache,g.expert_bytes
    trace = iter(records)
    for r in rows:
        payload = [0,0]
        # Include the loader's probe in the (excluded) warm-up.
        left = r['stats']['selections']
        while left:
            il,width,ids = next(trace)
            assert 0<len(ids)<=left
            left -= len(ids)
            c,size = by_layer[il]
            misses,cpu = c.plan(il,ids,width,0,lambda _:0)
            assert not cpu
            payload[int(len(ids)==width)] += misses*size
        if tuned:
            assert payload[0]==r['stats']['batch_bytes'] and sum(payload)==r['stats']['uploaded'], (r['label'],payload,r['stats'])
        yield payload
    assert next(trace,None) is None

def main(paths):
    folder = Path(__file__).parent
    data = [json.loads(s) for s in (folder/'runs.jsonl').read_text().splitlines()]
    results = []
    for block,path in enumerate(paths):
        rows = [r for r in data if r['engine']=='blazer' and r['block']==block]
        assert len(rows)==6 and hashlib.sha256(Path(path).read_bytes()).hexdigest()==rows[0]['traceHash']
        _,k,groups,records = sim['read_trace'](path)
        prev,now = [list(sizes(groups,k,records,rows,t)) for t in [False,True]]
        results.extend([block,r['label'],*a,*b] for r,a,b in zip(rows,prev,now) if r['label']!='Warmup')
    assert len(results)==30
    with (folder/'residency.csv').open('w', newline='') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['block','label','previous_batch','previous_single','new_batch','new_single'])
        writer.writerows(results)

if __name__=='__main__':
    main(sys.argv[1:])
