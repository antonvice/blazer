"""Simulate prompt chunking on identical observed routes. Only a traffic estimate."""
from collections import Counter
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'qwen4-long'))
from screen import Cache,sim

def regroup(trace,limit):
    _,k,groups,records=trace
    pending={}
    for il,width,row in records:
        if len(row)>width and len(pending.get(il,()))+len(row)<=limit*width:
            pending.setdefault(il,[]).extend(row)
            continue
        for layer,ids in pending.items():
            yield layer,k,ids
        pending.clear()
        if len(row)>width:
            pending[il]=list(row)
        else:
            yield il,width,row
    assert not pending

def test(trace,budget,batch,weighted):
    _,k,groups,records=trace
    layers={}
    for g in groups:
        c=Cache(g.layers,g.n_expert,sim['n_slots_of'](g,budget,0,k))
        for il,owner in g.layers.items():
            assert il==owner
            layers[il]=c,g.expert_bytes
    traffic=[0,0]
    calls=hits=0
    for il,k,ids in regroup(trace,batch):
        c,size=layers[il]
        n=len(ids)//k
        reuse=weighted and n>32
        c.floor=n if reuse else 0
        c.hist=Counter(ids) if reuse else None
        c.gain=1 if reuse else 0
        misses,_=c.plan(il,ids,k,0,lambda _:0)
        traffic[int(n==1)]+=misses*size
        if n>1:
            calls+=len(set(ids))
            hits+=len(set(ids))-misses
    return *traffic,hits,calls

if __name__=='__main__':
    t=sim['read_trace'](sys.argv[1])
    print('cache_mib,ubatch,weighted,batch_bytes,single_bytes,hits,lookups')
    for budget in [8192,4096,6144,10240]:
        for batch in ([32,128,256,512,1024,2048] if budget==8192 else [512,1024,2048]):
            for weighted in range(1+(batch>32)):
                print(budget,batch,weighted,*test(t,budget,batch,weighted),sep=',',flush=True)
