"""Independent FP64 verification of fresh paired outcomes and candidate forecasts."""
from itertools import product
import sys
import time

import numpy as np
import torch
from scipy.special import erf

from az.model import W,trace
from cube import split
from paired import FIELDS,SIZES
from paired_report import design
from regional import strata
from study import load


def check_inputs(seed):
    m=strata(seed,256).x
    # Independent order check on both final magnitudes and both prefix permutations.
    block=m.reshape(3,2,2,-1,3)
    np.testing.assert_array_equal(block[:,0],block[:,1][...,[1,0,2]])
    np.testing.assert_array_equal(block[:,:,0,:,:2],block[:,:,1,:,:2])
    a,b,c=erf(block[:,0]/np.sqrt(2)).transpose(3,0,1,2)
    assert np.all(a>b) and np.all(c[0]>a[0]) and np.all(c[1:]<a[1:])
    np.testing.assert_allclose(c[1:].sum(1),a[1:,0],rtol=0,atol=1e-12)
    assert ((c[1,0]>b[1,0])==(c[1,1]>b[1,1])).all()
    assert np.all(c[2,0]<b[2,0]) and np.all(c[2,1]>b[2,1])
    signed=m[:,None]*np.array(list(product((1,-1),repeat=3)))[None]
    x=signed.reshape(-1,3)
    lo,mid,hi=abs(x).argsort(1).T
    y=np.where(x.prod(1)>0,mid,lo)
    return torch.from_numpy(x),y,3-hi-y,hi


def inspect(seed,weights,stats):
    x,y,other,third=check_inputs(seed)
    row=np.arange(len(x))
    # S, both mistakes, candidate signal and crossed outcomes without T-D score code.
    keys='S acc wrong_partner wrong_third T S_low S_high S16 T_low T_high acc_low acc_high'.split()
    ix=[FIELDS.index(k) for k in keys]
    worst=0
    for j,(w,s) in enumerate(zip(weights.reshape(-1,weights.shape[-1]),stats.reshape(-1,len(FIELDS)))):
        a,r,o=map(torch.from_numpy,split(w))
        h=(x[:,0,None]*a).relu_()
        for k in (1,2):
            h=(x[:,k,None]*a).addmm_(h,r.T).relu_()
        logits=(h@o.T).numpy()
        if j==0:
            np.testing.assert_allclose(logits,trace(W(*split(w)),x)[0].numpy(),atol=1e-12)
        answer=logits.argmax(1)
        z=logits[row,y]
        gap=z-logits[row,other]
        hit=(answer==y)
        all8=((gap>0)&(z>logits[row,third])).reshape(3,2,2,256,8).all(-1)
        low,high=all8[2].mean((0,2))
        both=all8[2].all(1).mean()
        def levels(v):
            return v.reshape(3,2,2,256,8)[2].mean((0,2,3))
        actual=np.array([all8.mean(),hit.mean(),(answer==other).mean(),(answer==third).mean(),
                         gap.mean(),low,high,both,*levels(gap),*levels(hit)])
        diff=abs(actual-s[ix])
        assert not np.any(diff[[0,1,2,3,5,6,7,10,11]]), (seed,diff)
        assert diff.max()<1e-11
        worst=max(worst,diff.max())
    print('verified',seed,np.prod(weights.shape[:-1]),'max deviation',worst,flush=True)


@torch.inference_mode()
def verify(limit):
    torch.set_num_threads(1)
    data=load('predict')
    data.update(load('test'))
    for d,n in SIZES.items():
        x={k:v[:limit] for k,v in design(data,d).items()}
        print('d',d,'starts',len(x['state']),flush=True)
        inspect(1785101,x['pred'],x['predscore'])
        for j in range(2):
            inspect(1790400+j,x['actual'],x['observed'][:,j])
        inspect(1790402,x['released'],x['future'])
    x=load('rival')
    print('d12 independent training forecasts')
    inspect(1785101,x['pred'][:limit],x['predscore'][:limit])


if __name__=='__main__':
    t=time.process_time()
    verify(int(sys.argv[1]) if len(sys.argv)>1 else max(SIZES.values()))
    print('CPU',time.process_time()-t)
