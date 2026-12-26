"""Extract one routed Q4_K gate/up set and a bounded sample of real decode misses."""
import runpy,sys
from pathlib import Path
import numpy as np
from gguf import GGUFReader,GGMLQuantizationType,quants

work=Path('.cache/q4ctx')
path=next(Path('.cache/q4moe').glob('Qwen4-35B*XL-00001-of-00002.gguf'))
tensors={t.name:t for t in GGUFReader(str(path)).tensors}
sim=runpy.run_path('.cache/native/llama-src/scripts/moe-cache-tune.py')
_,k,groups,records=sim['read_trace'](sys.argv[1])
layers={}
for g in groups:
    c=sim['ClassLRU'](g.layers,g.n_expert,sim['n_slots_of'](g,8192,0,k))
    for il,owner in g.layers.items():
        assert il==owner
        layers[il]=c
def span(layer,part,id):
    t=tensors[f'blk.{layer}.ffn_{part}_exps.weight']
    n=t.n_bytes//int(t.shape[-1])
    return (int(t.data_offset)+id*n,n)
events=[]
chosen=None
started=False
for il,width,ids in records:
    c=layers[il]
    if len(ids)>width*32:
        started=True
    if started and len(ids)==width:
        if il==0 and chosen is None:chosen=ids
        for e in set(ids):
            if c.slot_map[il][e]>=c.n_slots:
                events.append([v for part in ['gate','up','down'] for v in span(il,part,e)])
    c.plan(il,ids,width,0,lambda _:0)
    if len(events)>=512:break
assert len(events)>=256 and len(chosen)==8
np.savetxt(work/'reads.txt',events[:256],fmt='%d')
x=np.random.default_rng(173).normal(size=2048).astype('f')
x.tofile(work/'input.f32')
def project(part):
    tensor=tensors['blk.0.ffn_'+part+'_exps.weight']
    assert tensor.tensor_type==GGMLQuantizationType.Q4_K
    q=tensor.data[list(chosen)].reshape(-1,8*144)
    q.tofile(work/(part+'.q4k'))
    return quants.dequantize(q,tensor.tensor_type)@x
g=project('gate')
y=g*project('up')/(1+np.exp(-g))
assert np.isfinite(y).all()
y.astype('f').tofile(work/'swiglu.f32')
print(chosen,len(y),len(events[:256]))
