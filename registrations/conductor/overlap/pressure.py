"""Acquisition locked separately for ordinary cuts and post-intervention outcomes."""
import sys
from time import process_time
from pathlib import Path
from functools import cache
import hashlib
import numpy as np
from scipy.special import ndtri
from az import tiny
from az.native import F64,I32,INT,kernel
from expected import forecast,formula,parameters,solve,reset,status,leggauss
from measure import moment
BASE=Path(__file__).parent
SAVE=BASE/'trial';SAVE.mkdir(exist_ok=True)
HOLD=range(3300000,3300256)
AGES=[2048,8192]
TAPS=[64,256,1024,2048,4096]
METHODS=['ordinary','remove','invert','double','first','second','step','reverse','sham','small','tie','random']
FAC=[1.,0.,2.]
CUTS=np.array([-2*np.log(.99),np.sqrt(2)*ndtri(.505)])
def fn():
    return kernel(__file__,'step',(INT,INT,INT,F64,F64,I32,I32,F64,F64),'-march=native','-ffast-math','-fopenmp-simd')
def advance(t,state,modes,x,card):
    z=np.empty((len(x),len(state),10))
    assert x.shape==(len(x),2,1024) and state.shape==(len(modes),3,10) and len(x)==len(card)
    assert min(modes)>=0 and max(modes)<12
    fn()(t,len(x),len(modes),x,state,np.ascontiguousarray(modes,np.int32),np.ascontiguousarray(card,np.int32),CUTS,z)
    assert np.isfinite(z).all()
    return z
def prefix(seed):
    rng=np.random.default_rng([seed,0])
    s=np.zeros((1,3,10));s[0,0]=tiny.initial(seed)
    q=[]
    for t in range(0,max(AGES),512):
        advance(t,s,[0],rng.normal(size=(512,2,1024)),np.zeros(512,np.int32))
        if t+512 in AGES:q.append(s[0].copy())
    return q
def eligible(w):return all(v[0] for v in status(w[None])) and len(list(parameters(w)))==2
def values(s,j):
    w=s[0]
    if not eligible(w):return dict(state=s,valid=False)
    pre=np.array([forecast(s,AGES[j],TAPS,scheme) for scheme in ['sat','cube','linear']])
    ref=np.stack([reset(w,rho) for rho in FAC])
    p=[]
    for sign,a,b,l,h in parameters(w):
        val,tol=formula(a,b,l,h)
        v=moment(a,b,l,h)
        s2=moment(a,b,l,h,2)
        small=moment(a,b,l,h,rad=np.sqrt(CUTS[0]))
        p.append([val,tol,v,s2,small])
    return dict(state=s,valid=True,weights=ref,pred=pre,probe=np.array(p))
def treat(d,j,seed):
    if not d['valid']:return dict(valid=False)
    z=np.repeat(d['state'][None],len(FAC)*len(METHODS),axis=0)
    z[:,0]=np.repeat(d['weights'],len(METHODS),axis=0)
    rng=np.random.default_rng([seed,1+j])
    flip=np.random.default_rng([seed,4+j])
    ids=np.tile(np.arange(len(METHODS)),len(FAC))
    path=[]
    for t in range(0,max(TAPS),512):
        x=rng.normal(size=(512,2,1024))
        count=flip.binomial(1024,.01,512)
        q=advance(AGES[j]+t,z,ids,x,count)
        path.extend([q[k-t-1].copy() for k in TAPS if t<k<=t+512])
    return dict(valid=True,weights=np.stack(path).reshape(len(TAPS),len(FAC),len(METHODS),10))
def digest(d):
    h=hashlib.sha256()
    for k,v in sorted(d.items()):h.update(k.encode()+np.ascontiguousarray(v).tobytes())
    return h.hexdigest()
def target(seed,j,tag):return SAVE/f'{tag}-{seed}-{j}.npz'
def read(seed,j,tag):return dict(np.load(target(seed,j,tag)))
def campaign(tag):
    tic=process_time()
    h=hashlib.sha256()
    for i,seed in enumerate(HOLD):
        new=tag=='pre' and not all(target(seed,j,tag).exists() for j in range(2))
        if new:starts=prefix(seed)
        for j in range(2):
            f=target(seed,j,tag)
            if f.exists():d=dict(np.load(f))
            else:
                if tag=='pre':d=values(starts[j],j)
                elif tag=='post':
                    inp=read(seed,j,'pre');d=treat(inp,j,seed);d['source']=digest(inp)
                else:raise KeyError(tag)
                tmp=f.with_suffix('.tmp.npz')
                np.savez(tmp,**d);tmp.replace(f)
            h.update(digest(d).encode())
        if i%16==15:print(tag,i+1,process_time()-tic,flush=True)
    print('seal',tag,h.hexdigest())
def smoke():
    seed=885840
    z=np.zeros((1,3,10));z[0,0]=tiny.initial(seed)
    rng=np.random.default_rng(885841)
    q=advance(0,z,[0],rng.normal(size=(512,2,1024)),np.zeros(512,np.int32))
    np.testing.assert_allclose(q,tiny.train(tiny.initial(seed),885841,512)[1:],atol=1e-12)
    z=prefix(885800)
    for j in range(2):
        for i in range(8):
            seed=885800+i
            d=values(prefix(seed)[j],j)
            if not d['valid']:continue
            v=treat(d,j,seed)
            c=solve(d['weights'])
            np.testing.assert_allclose(c['cut'],np.tile(c['cut'][:1],(3,1)),atol=1.e-10)
            print('smoke',seed,AGES[j],v['weights'].shape,d['probe'][:,2].round(9),digest(d))
            break
        else:raise AssertionError()
if __name__=='__main__':
    if sys.argv[1]=='smoke':smoke()
    else:campaign(sys.argv[1])
