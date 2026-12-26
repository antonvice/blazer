"""Offline cost model selection. The production scheduler only uses Mojo."""
from pathlib import Path
import json, sys
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten

D=Path(__file__).parent
W=Path('.cache/q4sched')
H=16
mx.set_default_device(mx.cpu)

def dataset(raw):
    # One random active expert was timed at each step. Keep that fraction
    # of true non-reuses as well to avoid undersampling the positive class.
    rng=np.random.default_rng(761)
    rows=[]
    depth=1+int(raw[:,1].max())
    for chat in np.unique(raw[:,0]):
        part=raw[raw[:,0]==chat]
        for layer in range(depth):
            events=part[part[:,1]==layer]
            last={}
            by_id={}
            history={}
            touches=[]
            for t,event in enumerate(events):
                ids=event[7:]
                gaps=[8/(8+t-last[e]) if e in last else 0 for e in ids]
                peer=sum(gaps)/len(ids)
                for j,e in enumerate(ids):
                    previous=history.get(e,[[0.,0.]]*4)
                    rank=1-j/len(ids)
                    sequence=previous[1:]+[[gaps[j],rank]]
                    features=[v[0] for v in sequence]+[rank,(layer+1)/depth,peer,sum(v[0] for v in sequence)/4]
                    touch=[features,sequence,[[g,1-i/len(ids)] for i,g in enumerate(gaps)],None]
                    if e in last and t-last[e]<=H:
                        prior=by_id[e]
                        prior[3]=(event[6]-event[5])/1000 if e==event[2] else False
                    if t+H<len(events): touches.append(touch)
                    by_id[e]=touch
                    last[e]=t
                    history[e]=sequence
            for x,s,g,y in touches:
                if y is False or (y is None and rng.integers(8)!=0): continue
                rows.append((chat,x,s,g,0 if y is None else y))
    return [np.asarray(a,dtype='f') for a in zip(*rows)]

class Model(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.head=nn.Linear(8,1)
        if kind=='linear': return
        if kind=='MLP':
            self.hidden=nn.Linear(8,8)
            return
        self.embed=nn.Linear(2,8)
        self.combine=nn.Linear(16,8)
        if kind=='SSM':
            self.rate=mx.linspace(-2,2,8)
        if kind=='spiking':
            self.rate=mx.zeros((8,))
        if kind=='transformer':
            self.pos=mx.random.normal((4,8))*.1
            self.qkv=nn.Linear(8,24)
            self.norm=nn.LayerNorm(8)
            self.ff=nn.Sequential(nn.Linear(8,16),nn.ReLU(),nn.Linear(16,8))
        if kind=='graph':
            self.message=nn.Linear(8,8)

    def __call__(self,x,s,g):
        if self.kind=='linear': return self.head(x)[:,0]
        if self.kind=='MLP': return self.head(nn.relu(self.hidden(x)))[:,0]
        if self.kind=='graph':
            # Complete co-routing graph. Every expert gets a pooled message.
            h=self.message(nn.relu(self.embed(g))).mean(axis=1)
        elif self.kind=='transformer':
            z=self.embed(s)+self.pos
            q,k,v=mx.split(self.qkv(z),3,axis=-1)
            a=mx.softmax((q@k.transpose(0,2,1))/8**.5,axis=-1)
            z=self.norm(z+a@v)
            h=(z+self.ff(z))[:,-1,:]
        else:
            # Diagonal state-space scan or leaky integrate-and-fire with
            # hard forward spikes and a sigmoid surrogate during training.
            z=self.embed(s)
            h=0
            spikes=0
            for i in range(4):
                h=mx.sigmoid(self.rate)*h+z[:,i,:]
                if self.kind=='spiking':
                    smooth=mx.sigmoid(5*(h-.5))
                    spike=smooth+mx.stop_gradient((h>.5).astype(mx.float32)-smooth)
                    h=h-.5*spike
                    spikes=spikes+spike
            if self.kind=='spiking': h=spikes/4
        return self.head(nn.relu(self.combine(mx.concatenate([x,h],axis=1))))[:,0]

def fit(kind,data,train,val,target):
    mx.random.seed(37)
    rng=np.random.default_rng(37)
    model=Model(kind)
    opt=optim.Adam(learning_rate=.008)
    x,s,g,y=[mx.array(a) for a in (*data,target)]
    def loss(m,i):
        return mx.mean((m(x[i],s[i],g[i])-y[i])**2)
    step=nn.value_and_grad(model,loss)
    best=float('inf')
    for epoch in range(24):
        order=rng.permutation(train)
        for j in range(0,len(order),512):
            _,grads=step(model,mx.array(order[j:j+512],dtype=mx.int32))
            opt.update(model,grads)
            mx.eval(model.parameters(),opt.state)
        pred=np.array(model(x,s,g))
        error=np.mean((pred[val]-target[val])**2)
        if error<best:
            best=error
            chosen=pred
            weights={k:np.array(v) for k,v in tree_flatten(model.parameters())}
    return chosen,weights

def ngram(sequence,train,target):
    # Back off from four quantized access events to shorter suffixes.
    token=np.searchsorted([.01,.25,.5,.8],sequence[:,:,0])*3+(sequence[:,:,1]*2).astype(int)
    estimate=np.full_like(target,target[train].mean())
    key=np.zeros(len(target),int)
    for col in range(3,-1,-1):
        key=15*key+token[:,col]
        n=np.bincount(key[train],minlength=int(key.max())+1)
        total=np.bincount(key[train],weights=target[train],minlength=len(n))
        estimate=(total[key]+20*estimate)/(n[key]+20)
    return estimate

def export(w):
    def vec(a):return 'V('+', '.join(f'{v:.9g}' for v in a)+')'
    lines=['"""Generated by research/qwen4-scheduler/train.py. Expected upload milliseconds."""',
           'comptime V = SIMD[DType.float32, 8]','','','@always_inline',
           'def benefit(gaps: SIMD[DType.float32, 4], rank: Float32, depth: Float32, peer: Float32) -> Float32:',
           '    var z = '+vec(w['hidden.bias'])]
    for v,x in zip(w['hidden.weight'].T,['gaps[0]','gaps[1]','gaps[2]','gaps[3]','rank','depth','peer','(gaps.reduce_add() * 0.25)']):
        lines.append('    z += '+vec(v)+' * '+x)
    lines.append('    return (max(z, V(0)) * '+vec(w['head.weight'][0])+').reduce_add() + '+f"{w['head.bias'][0]:.9g}")
    Path('engine/time_net.mojo').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    raw=np.loadtxt(sys.argv[1],delimiter=',',dtype=np.int64)
    assert set(raw[:,0])==set(range(8)) and np.all((raw[:,7:]==raw[:,2,None]).sum(axis=1)==1)
    chat,x,s,g,y=dataset(raw)
    train=np.where(chat<6)[0]
    val=np.where(chat==6)[0]
    test=np.where(chat==7)[0]
    # Bound timing outliers in the training loss only. Keep signed differences.
    target=np.clip(y,-2.5,2.5)
    models={'mean':np.full_like(y,target[train].mean()),'ngram':ngram(s,train,target)}
    weights={}
    for k in ['linear','MLP','SSM','spiking','graph','transformer']:
        models[k],weights[k]=fit(k,(x,s,g),train,val,target)
        print(k,flush=True)
    teacher=min(weights,key=lambda k:np.mean((models[k][val]-target[val])**2))
    # Only a SIMD MLP goes into the tight loop. Distill larger winners if helpful.
    if teacher!='MLP':
        mix=target.copy()
        mix[train]=.5*(target[train]+models[teacher][train])
        models['distilled'],weights['distilled']=fit('MLP',(x,s,g),train,val,mix)
    selected=min([k for k in ('MLP','distilled') if k in models],key=lambda k:np.mean((models[k][val]-target[val])**2))
    export(weights[selected])
    np.savez(W/'deploy.npz',**weights[selected])
    def metrics(v,i):
        return dict(rmse=float(np.mean((v[i]-target[i])**2)**.5),mae_raw=float(abs(v[i]-y[i]).mean()),
                    top_quarter_ms=float(y[i][np.argsort(-v[i])[:len(i)//4]].mean()))
    report=dict(pairs=len(raw),median_us=float(np.median(raw[:,6]-raw[:,5])),sizes=list(map(len,[train,val,test])),
                teacher=teacher,deployed=selected,validation={k:metrics(v,val) for k,v in models.items()},
                test={k:metrics(v,test) for k,v in models.items()},quantiles=np.quantile(models[selected][train],[0,.1,.25,.5,.75,.9,1]).tolist())
    (D/'models.json').write_text(json.dumps(report,indent=2)+'\n')
    print(teacher,selected,report['sizes'],report['quantiles'])
    print({k:round(v['rmse'],5) for k,v in report['test'].items()})
