"""Construct forecasts strictly from a prefix and fixed independent Gaussian probes."""
import sys, time
import numpy as np
from train import load, rng, R, STEP, WORK
from probe import panel, split
from collect import DEV, HELD, CUT

def pre(i):
    if i>=500:
        return load(i)[:CUT//STEP+1].astype(float)
    with np.load(WORK/f'prefix{i:03d}.npz') as z:
        return z['h'].astype(float)

def project(h, i, t, n=4096):
    idx=t//STEP
    w,m,v=h[idx]
    a,r,o=split(w)
    v=np.sqrt(v[R].reshape(16,16))
    m=m[R].reshape(16,16)
    x=rng(5673000+i,t).standard_normal((n,10))
    f=panel(w,x)
    co=f['occ']/(f['open_j']+1e-10)
    load=f['live']/(f['rms']+1e-10)
    xfer=f['power']
    leak=load/np.sqrt(co+1e-8)
    neg=np.maximum(-r,0)
    drift=h[max(0,idx-8),0,R].reshape(16,16)-r
    dv=np.sqrt(h[max(0,idx-8),2,R].reshape(16,16))/(v+1e-10)
    small=f['lsmall']/(f['l1']+1.e-10)
    skew=f['grad']/(f['l1']+1.e-10)
    smallgrad=f['small']/(f['l1']+1.e-10)
    out=dict(r=r,neg=neg,v=v,m=m,mv=m/(v+1e-8),a=a[None,:],b=a[:,None],
             rank=(-a).argsort().argsort(),top=(a.argmax()==np.arange(16)).astype(float),
             diag=np.eye(16),rms=f['rms'],gain=f['reach'][:,None],q=co,live=load,
             oi=f['open_i'][:,None],oj=f['open_j'],occ=f['occ'],power=xfer,
             leak=leak,small=small,skew=skew,sg=smallgrad,grad=f['grad'],
             gradv=f['grad']/(v+1.e-8),dev=f['rmse'],drift=drift,dv=dv)
    return {k:np.broadcast_to(y,(16,16)).ravel() for k,y in out.items()}

def get(stage, ids):
    start=time.process_time()
    for t in [0,8192,16384]:
        packs=[project(pre(i),int(i),t) for i in ids]
        data={k:np.stack([p[k] for p in packs]) for k in packs[0]}
        np.savez(WORK/f'{stage}{t}features.npz',**data)
        print('features',t,len(ids),time.process_time()-start)
if __name__=='__main__':
    for stage in sys.argv[1:]:
        get(stage, DEV if stage=='dev' else HELD)
