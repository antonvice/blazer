"""Choose a log-frequency adjustment on earlier chats, outside the 30-chat evaluation."""
from pathlib import Path
from collections import Counter
import json,sys,csv
import numpy as np
sys.path.insert(0,str(Path('research/qwen4-long').resolve()))
from screen import Cache,sim

class Ranked(Cache):
    def class_of(self,key):
        c=super().class_of(key)
        if self.bonus is not None:
            b=self.bonus[key%self.n_expert]
            c=min(7,max(0,c+b)) if self.add else max(c,b)
        return c

def scores(events,depth):
    # Same decode-only state as the Mojo worker.
    model=np.load('.cache/q4sched/deploy.npz')
    x=[]
    for rows in events:
        clocks=Counter()
        last={}
        gaps={}
        for t,(il,k,ids) in enumerate(rows):
            if len(ids)!=k: continue
            current=[]
            for j,e in enumerate(ids):
                key=(il,e)
                age=clocks[il]-last[key] if key in last else 0
                val=(8/(8+age)) if age else 0
                gaps[key]=gaps.get(key,[0.]*4)[1:]+[val]
                last[key]=clocks[il]
                current.append(gaps[key]+[1-j/k,(il+1)/depth,0,sum(gaps[key])/4])
            clocks[il]+=1
            peer=sum(v[3] for v in current)/k
            for v in current: v[6]=peer
            x.extend(current)
    z=np.array(x,dtype='f')@model['hidden.weight'].T+model['hidden.bias']
    return (np.maximum(z,0)@model['head.weight'].T+model['head.bias']).ravel()

def count(groups,events,k,points,scale,center):
    table={}
    for g in groups:
        cache=Ranked(g.layers,g.n_expert,sim['n_slots_of'](g,8192,0,k))
        for il in g.layers: table[il]=(cache,g.expert_bytes)
    bonus=iter(np.floor((points-center)*abs(scale)+.5).astype(int).tolist())
    for rows in events:
        traffic=[0,0]
        for il,width,ids in rows:
            c,size=table[il]
            n=len(ids)//width
            c.hist=Counter(ids) if n>=32 else None
            c.floor=n if c.hist else 0
            c.gain=1
            c.add=scale>=0
            c.bonus={e:next(bonus) for e in ids} if n==1 else None
            misses,_=c.plan(il,ids,width,0,lambda _:0)
            traffic[int(n==1)]+=misses*size
        yield traffic
    assert next(bonus,None) is None

if __name__=='__main__':
    p=Path(Path('.cache/q4sched/calibrate.log').read_text().splitlines()[0])
    stats=[json.loads(r)['stats'] for r in (p/'runs.jsonl').read_text().splitlines()]
    _,k,groups,records=sim['read_trace'](p/'probe.trace')
    stream=iter(records)
    events=[]
    for row in stats[:7]: # warm-up and training chats
        rows=[]
        left=row['selections']
        while left>0:
            rec=next(stream)
            left-=len(rec[2])
            rows.append(rec)
        assert left==0
        events.append(rows)
    points=scores(events,1+max(il for g in groups for il in g.layers))
    with (Path(__file__).parent/'screen.csv').open('w') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['scale','center_ms','prefill_bytes','single_bytes'])
        for a,b in [(0,0)]+[(a,b) for a in (2,4,8) for b in (.4,.6,.8,1.)]+[(a,b) for a in (-2,-4,-8) for b in (.3,.5,.65,.75,.85)]:
            values=list(count(groups,events,k,points,a,b))
            if not a:
                for v,r in zip(values,stats):
                    assert sum(v)==r['uploaded'], (v,r['uploaded'])
            pair=np.sum(values[1:],axis=0)
            print(a,b,*np.round(pair/2**30,3),flush=True)
            out.writerow([a,b,*pair])
