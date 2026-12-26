"""Compare the linked Mojo model to NumPy on every sampled router decision."""
import ctypes as c
from pathlib import Path
import numpy as np

work=Path('.cache/q4sched')
model=np.load(work/'deploy.npz')
pairs=np.loadtxt(work/'train.csv',delimiter=',',dtype=np.int32)
assert (pairs[:,5:7]>=0).all() and np.all((pairs[:,7:]==pairs[:,2,None]).sum(axis=1)==1)
fn=c.CDLL('.cache/native/build/bin/libllama.dylib').blazer_time_scores
ip=np.ctypeslib.ndpointer(np.int32,ndim=1,flags='C_CONTIGUOUS')
fp=np.ctypeslib.ndpointer(np.float32,ndim=1,flags='C_CONTIGUOUS')
fn.argtypes=[ip,c.c_int,c.c_int,c.c_int,c.c_int,c.c_int,ip,fp,fp]
fn.restype=None
peak=0
depth=pairs[:,1].max()+1
for chat in np.unique(pairs[:,0]):
    rows=pairs[pairs[:,0]==chat]
    for il in range(depth):
        previous=np.zeros(256,dtype='i')
        history=np.zeros((256,4),'f')
        last=previous.copy()
        state=history.ravel().copy()
        scores=np.zeros(256,'f')
        for step,ids in enumerate(rows[rows[:,1]==il,7:],1):
            fn(ids,len(ids),256,step,il,depth,last,state,scores)
            history[ids,:3]=history[ids,1:]
            history[ids,3]=np.where(previous[ids],8/(8+step-previous[ids]),0)
            previous[ids]=step
            h=history[ids]
            x=np.column_stack([h,1-np.arange(8)/8,np.full(8,(il+1)/depth),np.full(8,h[:,3].mean()),h.mean(1)])
            z=np.maximum(0,x@model['hidden.weight'].T+model['hidden.bias'])
            expected=(z@model['head.weight'].T+model['head.bias']).ravel()
            diff=abs(expected-scores[ids]).max()
            assert diff < 1e-5, (il,step,diff)
            peak=max(peak,diff)
        np.testing.assert_array_equal(last,previous)
        np.testing.assert_allclose(state,history.ravel(),atol=1e-6)
print(len(pairs)*8, 'scores, max absolute error in ms',peak)
