"""Replay recorded Qwen4 routes through the pinned cache simulator. No model execution."""
import math
from collections import Counter
from pathlib import Path
import runpy
import sys

sim = runpy.run_path('.cache/native/llama-src/scripts/moe-cache-tune.py')

class Cache(sim['ClassLRU']):
    def victim(self, il):
        # Same eight LRU heads as the pinned model, with a configurable age floor.
        victim, worst = -1, -1
        for rank,slot in enumerate(self.head):
            while slot>=0 and self.is_selected(il,self.key_of[slot]):
                slot=self.next[slot]
            if slot<0:
                continue
            key=self.key_of[slot]
            if key<0:
                return slot
            age=self.clock[key//self.n_expert]-self.last_use[key]
            penalty=math.ldexp(age+self.floor,-rank)
            if penalty>worst:
                victim,worst=slot,penalty
        assert victim>=0
        return victim

    def use(self, il, key):
        extra = self.hist[key % self.n_expert] - 1 if self.hist else 0
        self.crf[key] = sim['f32'](self.decayed_crf(il,key) + 1 + self.gain * extra)
        self.last_use[key] = self.clock[il]

def merged(records):
    # In these calibration captures each prompt starts with a 32-token ubatch.
    # Merge consecutive same-layer prompt positions, leaving decode untouched.
    group = {}
    for il,k,ids in records:
        if len(ids)>k:
            group.setdefault(il,[]).extend(ids)
        else:
            for layer,row in group.items():
                yield layer,k,row
            group.clear()
            yield il,k,ids
    assert not group

def replay(trace,wide,gain,half,floor,step):
    _,k,groups,records=trace
    layer={}
    for g in groups:
        c=Cache(g.layers,g.n_expert,sim['n_slots_of'](g,8192,0,k))
        c.CRF_HALF_LIFE=half
        c.gain=gain
        c.floor=floor
        for il,owner in g.layers.items():
            assert il==owner
            layer[il]=c,g.expert_bytes
    data=[0,0]
    for il,k,ids in merged(records) if wide else records:
        c,size=layer[il]
        c.hist=Counter(ids) if gain and len(ids)>k else None
        misses,_=c.plan(il,ids,k,0,lambda _:0)
        c.clock[il]-=max(0,len(ids)//k-step)
        data[int(len(ids)==k)] += misses*size
    return data

if __name__=='__main__':
    print('file,wide,gain,half_life,floor,step,prompt_bytes,decode_bytes')
    trials=[(0,0,128,0,32),(1,0,128,0,32),(1,1,128,0,32),(0,1,128,0,32),(0,1,128,64,32)]
    for half in [8,16,32,64,128,256,512]:
        for gain in [0,0.25]:
            for floor in [0,8]:
                trials.append((0,gain,half,floor,32))
    for path in sys.argv[1:]:
        trace=sim['read_trace'](path)
        for config in trials:
            a,b=replay(trace,*config)
            print(Path(path).parent.name,*config,a,b,sep=',',flush=True)
