"""Fit two 4x8x1 ReLU predictors offline. No Python or model loader at inference."""
from pathlib import Path
import json,runpy,sys
import numpy as np

out=Path(__file__).parent
sim=runpy.run_path('.cache/native/llama-src/scripts/moe-cache-tune.py')
rng=np.random.default_rng(173)
def fit(data):
    x,y=data
    x,y=x.reshape(-1,4).astype('f'),y.ravel().astype('f')
    w=rng.normal(0,.7,(4,8)).astype('f')
    b=np.full(8,.1,'f')
    v=rng.normal(0,.4,8).astype('f')
    d=np.zeros(1,'f')
    for epoch in range(12):
        idx=rng.permutation(len(x))
        for start in range(0,len(x),1024):
            ix=idx[start:start+1024]
            a=x[ix]
            h=np.maximum(a@w+b,0)
            g=(1/(1+np.exp(-(h@v+d)))-y[ix])*(.15/len(ix))
            z=(g[:,None]*v)*(h>0)
            w-=a.T@z
            b-=z.sum(0)
            v-=h.T@g
            d-=g.sum()
    return w,b,v,d[0]

def predict(params,x):
    w,b,v,d=params
    return np.maximum(x@w+b,0)@v+d

def code(name,model):
    w,b,v,d=model
    def vec(a):return 'V('+', '.join(f'{x:.9g}' for x in a)+')'
    return f'''
@always_inline
def {name}(a: Float32, b: Float32, c: Float32, d: Float32) -> Float32:
    var z = {vec(b)}
    z += {vec(w[0])} * a
    z += {vec(w[1])} * b
    z += {vec(w[2])} * c
    z += {vec(w[3])} * d
    return (max(z, V(0)) * {vec(v)}).reduce_add() + {d:.9g}
'''

def experts(files,batch=32):
    samples=[]
    for file in files:
        nl,k,groups,records=sim['read_trace'](file)
        assert k==8 and all(g.n_expert==256 for g in groups)
        ema=np.zeros((nl,256),'f')
        prior={}
        for il,width,ids in records:
            n=len(ids)//width
            if n<2 or (batch>32 and n!=batch):
                prior.pop(il,None)
                continue
            counts=np.bincount(ids,minlength=256)
            if il in prior and n==batch:
                samples.append((prior[il],counts>0))
            # Counts scaled by expected load for a uniform router.
            rate=counts/(counts+n/32)
            tail=np.bincount(ids[-8*width:],minlength=256)
            prev=ema[il]
            prior[il]=np.stack([rate,tail/(tail+min(n,8)/32),prev,counts>0],axis=1).astype('f')
            ema[il]=.75*prev+.25*rate
    return tuple(map(np.stack,zip(*samples)))

def expert_eval(model,data):
    x,y=data
    results={}
    for key,z in [('last',x[:,:,0]),('ema',x[:,:,2]),('network',predict(model,x))]:
        order=np.argsort(-z,axis=1,kind='stable')
        ranked=np.take_along_axis(y,order,axis=1)
        results[key]=dict(precision8=ranked[:,:8].mean(),recall96=ranked[:,:96].sum()/ranked.sum())
    return dict(rows=int(y.size),**results)

# Synthetic prefix identities only. The network sees four reuse features, never token IDs.
def streams(seed):
    gen=np.random.default_rng(seed)
    for _ in range(30):
        count=int(gen.integers(3,12))
        series=[]
        for j in range(180):
            if j%45==0:
                hot=gen.choice(36,count,replace=False)
                rate=gen.uniform(.45,.95)
            series.append(int(gen.choice(hot)) if gen.random()<rate else 100+j)
        yield series

def features(history,key):
    age=[i for i,v in enumerate(history[::-1],1) if v==key]
    return [1/(age[0] if age else 64),sum(t<=8 for t in age)/8,len(age)/32,1/age[1] if len(age)>1 else 0]

def prefix_train():
    samples=[]
    for seq in streams(1):
        for i in range(32,len(seq)-8):
            h=seq[i-32:i]
            for key in set(h):
                samples.append((features(h,key),key in seq[i:i+8]))
    return tuple(map(np.array,zip(*samples)))

def prefix_eval(model):
    results={}
    for rule in ['lru','frequency','network']:
        hits=total=0
        for seq in streams(2):
            live=[]
            for i,key in enumerate(seq):
                if key in live:
                    hits+=1
                    live.remove(key)
                elif len(live)==4:
                    h=seq[max(0,i-32):i]
                    scores=[0]*4 if rule=='lru' else [h.count(k) for k in live] if rule=='frequency' else predict(model,np.array([features(h,k) for k in live]))
                    live.pop(int(np.argmin(scores)))
                live.append(key)
                total+=1
        results[rule]=hits/total
    return results

if __name__=='__main__':
    paths=sys.argv[1:]
    assert len(paths)==6 and len(set(paths))==6
    train=experts(paths[:4])
    expert=fit(train)
    prefix=prefix_train()
    keep=fit(prefix)
    report=dict(expert_training_examples=train[1].size,prefix_training_examples=prefix[1].size,
                expert_validation=expert_eval(expert,experts(paths[4:5])),expert_test=expert_eval(expert,experts(paths[5:])),
                synthetic_prefix_test=prefix_eval(keep))
    doc=Path('.cache/q4ctx/sixteen.log')
    if doc.exists() and 'unloaded 0' in doc.read_text():
        trace=Path(doc.read_text().splitlines()[0])/'blazer.trace'
        report['document_512']=expert_eval(expert,experts([trace],512))
    print(json.dumps(report,indent=2))
    (out/'training.json').write_text(json.dumps(report,indent=2)+'\n')
    Path('engine/cache_net.mojo').write_text('''"""Generated by research/qwen4-context/train.py. Scores only influence physical cache placement."""
comptime V = SIMD[DType.float32, 8]
'''+code('expert_logit',expert)+code('prefix_logit',keep))
