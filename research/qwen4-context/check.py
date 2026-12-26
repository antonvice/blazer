"""Compare the linked Mojo policy with the training reference, including state updates."""
import ctypes as c
import sys
import numpy as np
import train

lib=c.CDLL('.cache/native/build/bin/libllama.dylib')
banks=lib.blazer_bank_count
banks.argtypes=[c.c_int,c.c_int,c.c_uint64,c.c_uint64]
for layers,budget,expected in [(16,8192,2),(16,4096,1),(8,8192,1),(16,0,1),(1,8192,1)]:
    assert banks(layers,256,budget<<20,20400<<20)==expected

assert len(sys.argv)==5, 'Expected four training traces in chronological order'
expert=train.fit(train.experts(sys.argv[1:]))
prefix=train.fit(train.prefix_train())
score=lib.blazer_prefix_logit
score.restype=c.c_float
for history in [[],[2],[3,2,3,3],[2]*32,[2]+[4]*31]:
    x=train.features(history,2)
    ages=[j for j,k in enumerate(history[::-1],1) if k==2]
    value=score(ages[0] if ages else 64,sum(a<=8 for a in ages),len(ages),ages[1] if len(ages)>1 else 0)
    np.testing.assert_allclose(value,train.predict(prefix,np.array(x)),atol=3e-6)

call=lib.blazer_prompt_scores
fp=np.ctypeslib.ndpointer(np.float32,ndim=1,flags='C_CONTIGUOUS')
call.argtypes=[np.ctypeslib.ndpointer(np.int32,ndim=1,flags='C_CONTIGUOUS'),c.c_int,c.c_int,c.c_int,fp,fp,fp,c.c_int]
call.restype=None
rng=np.random.default_rng(189)
for learned in (0,1):
    ema,priority,credit=np.zeros((3,256),'f')
    for n in (32,512,2048,32):
        ids=rng.integers(0,256,n*8,dtype=np.int32)
        if n==2048:
            ids[:]=np.arange(n*8)%8
        hist=np.bincount(ids,minlength=256)
        tail=np.bincount(ids[-64:],minlength=256)
        rate=hist/(hist+n/32)
        features=np.stack([rate,tail/(tail+.25),ema,hist>0],axis=1)
        expected=train.predict(expert,features) if learned else rate
        updated=.75*ema+.25*rate
        call(ids,n,8,256,ema,priority,credit,learned)
        np.testing.assert_allclose(priority,expected,atol=3e-6)
        np.testing.assert_allclose(ema,updated,atol=1e-6)
        np.testing.assert_array_equal(credit,2**np.clip((expected+3).astype(int),0,7) if learned else hist)
print('Mojo bank sizing, prefix logits, expert logits, EMA and residency credits passed')
