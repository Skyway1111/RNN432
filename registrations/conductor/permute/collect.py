"""Measure assignment after partial permutations."""
from pathlib import Path
import hashlib
import sys
import time
import numpy as np
from cube import design,choose,factor,field,read,readouts,out
from learn import forecast,run,zoo,torch
from centered import build,levels

N=96
taps=[64,256,1024]
home=out/'cases'
home.mkdir(exist_ok=True)
xp=np.random.default_rng(885401).normal(size=(1024,10))
def path(i,k,stage):return home/f'{i}_{k}_{stage}.npz'
def read0(i,k,stage):return dict(np.load(path(i,k,stage)))
def digest(d):
    z=hashlib.sha256()
    for k in sorted(d):
        z.update(k.encode());z.update(np.ascontiguousarray(d[k]).tobytes())
    return z.hexdigest()
def seal(tag):
    z=hashlib.sha256()
    for i in range(N):
        for k in range(3):z.update(digest(read0(i,k,tag)).encode())
    print(tag,z.hexdigest())
def save(i,k,tag,rows):
    y=path(i,k,tag)
    tmp=y.with_suffix('.tmp.npz')
    np.savez_compressed(tmp,**rows)
    tmp.replace(y)
def native(i):
    seed=885000+i
    state=zoo.training(zoo.initialize(seed))
    rng=torch.Generator().manual_seed(seed+1000000)
    for j in range(1,max(levels)+1):
        x=torch.randn(1024,10,generator=rng)
        zoo.update(state,x,x.sort(dim=1,stable=True).indices[:,-2])
        if j in levels:yield zoo.snapshot(state)
def arms(c,q,extra):
    raw,g=build(c,q)
    # Same raw and centered no-op, train only once. 0..15 raw, 16..30 centered.
    H=factor(c[0],q)
    scale_only=c*np.stack([H,1/H,1/H**2])
    moment_only=g[1]/np.stack([H,1/H,1/H**2])
    np.testing.assert_allclose(moment_only[0],c[0],atol=1.e-12)
    np.testing.assert_allclose(moment_only[1:,16:],c[1:,16:],atol=1.e-12)
    branches=np.concatenate([raw[:16],g[1:16],raw[[16,31,31-extra]],g[[16,31-extra]],
                             scale_only[None],moment_only[None]])
    assert len(branches)==38
    np.testing.assert_array_equal(branches[31,0,:272],c[0,:272])
    np.testing.assert_array_equal(branches[34,0,:272],c[0,:272])
    return branches
def summary(W,q,x):
    s=readouts(W,x)
    a,r,o=field.unpack(W,16,10)
    v=np.where(a>0,-np.linalg.norm(r,axis=1),-np.inf)
    top=np.argmax(np.concatenate([s,v[None]]),axis=-1)
    return np.r_[top if np.max(a)>0 else np.full(len(top),-1)]
def predictions(c,k,extra,times=taps):
    q=choose(c,xp)
    if c[0,q].min()<=0:
        return dict(c=c,q=q,valid=False,extra=extra)
    s=arms(c,q,extra)
    pre=forecast(s,levels[k],times,block=4)
    init=np.stack([summary(b[0],q,xp) for b in s])
    pred=np.stack([np.stack([summary(b,q,xp) if np.all(np.isfinite(b)) else np.full(8,-2) for b in a]) for a in pre])
    return dict(c=c,q=q,valid=True,extra=extra,init=init,pre=pre,pred=pred)
def acquire(i,k,data,times=taps):
    if not data['valid']:return dict(missing=True)
    arms0=arms(data['c'],data['q'],int(data['extra']))
    z=run(arms0,levels[k],885100+3*i+k,times)
    return dict(w=z[:,:,0].astype('f'),count=np.count_nonzero(~np.isfinite(z)),source=digest(data))
def smoke():
    for k,t in enumerate(levels):
        c=read(865004,t)
        times=[4,16]
        d=predictions(c,k,k+1,times)
        assert d['valid']
        # Pilot stream separate from held set.
        v=acquire(2010,k,d,times)
        J=design(d['q'])[-1]
        p=d['pre'];z=v['w']
        for b,l in [(0,32),(15,31),(30,34),(k+1,33),(k+16,35)]:
            np.testing.assert_allclose(p[:,l,J],p[:,b],atol=1.e-9)
            print('pilot equivalence',k,b,l,abs(z[:,l,J]-z[:,b]).max())
        assert v['count']==0
        print(t,v['w'].shape,digest(d))
def series(mode,start,stride):
    tic=time.process_time()
    for i in range(start,N,stride):
        if all(path(i,k,mode).exists() for k in range(3)):continue
        if mode=='pre':
            for k,c in enumerate(native(i)):
                if path(i,k,mode).exists():continue
                d=predictions(c,k,1+(3*i+k)%14)
                save(i,k,mode,d)
        elif mode=='post':
            for k in range(3):
                if path(i,k,mode).exists():continue
                d=read0(i,k,'pre')
                save(i,k,mode,acquire(i,k,d))
        else:raise ValueError(mode)
        print('complete',mode,i,round(time.process_time()-tic,2),flush=True)
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0]=='smoke':smoke()
    elif a[0]=='digest':seal(a[1])
    else:series(a[0],*map(int,a[1:]))
