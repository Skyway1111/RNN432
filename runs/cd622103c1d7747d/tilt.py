"""Development-only outer rule comparison."""
import sys
import time
import numpy as np
from scipy.special import betaincinv, ndtri
from common import STREAM, CACHE, panel, load
from explore import run, cfg, aux
import flow


def grid(m,seed,tilt=1., strata=2, tail=0, shape=0):
    f,r,u,pos=flow.layout(m,seed=seed,details=True)
    n=len(f);idx=np.arange(n)
    i,j,k,up=f[:,10:14].astype(int).T
    tag=1000*up+100*k + 10*np.minimum(i,j)+np.maximum(i,j)
    rng=STREAM(seed)
    v=rng.uniform(size=(n,9))
    if strata>0:
        for flag,h in ((0,2*m//24),(1,m//24)):
            z=idx[up==flag]
            z=z[np.argsort(tag[z],kind='stable')].reshape(-1,h)
            assert np.all(tag[z]==tag[z[:,0],None])
            for a in range(strata):
                r=np.argsort(rng.random(z.shape),axis=1)
                v[z,a]=(r+v[z,a])/h
            if shape:
                h0=(h//shape)*shape
                assert h==h0
                order=np.argsort(v[z,0],axis=1)
                ix=np.take_along_axis(z,order,1).reshape(-1,shape)
                r=np.argsort(rng.random(ix.shape),axis=1)
                v[ix,1]=(r+rng.uniform(size=ix.shape))/shape
    else:
        v=u
    weight=tilt*np.power(1-v[:,0],tilt-1.)
    T=betaincinv(8,3,1-(1-v[:,0])**tilt)
    a=(1-T)*np.where(up, np.sqrt(v[:,1]),v[:,1])
    f[idx,i]=f[idx,j]=-ndtri(np.where(up,a,1-T))
    f[idx,k]=np.where(up,ndtri(T),-ndtri(a))
    if tail==0:
        h=T*v[:,2]**(1/7)
        f[idx,pos[:,3]]=ndtri(h)
        f[idx[:,None],pos[:,4:]]=ndtri(h[:,None]*v[:,3:])
    elif tail==1:
        h=T[:,None]*np.cumprod(v[:,2:]**(1/np.arange(7,0,-1)),axis=1)
        f[idx[:,None],pos[:,3:]]=ndtri(h)
    elif tail==2:
        f[idx[:,None],np.sort(pos[:,3:])]=ndtri(T[:,None]*v[:,2:])
    elif tail==3:
        z=T*v[:,2]**(1/7)
        h=z*(1-v[:,3]**(1/6))
        f[idx,pos[:,3]]=ndtri(z)
        f[idx,pos[:,4]]=ndtri(h)
        f[idx[:,None],pos[:,5:]]=ndtri(h[:,None]+(z-h)[:,None]*v[:,4:])
    return f,weight


def designs():
    yield 'parent',dict(strata=0)
    for k in (1,2,3,9):
        yield f'latin{k}',dict(strata=k)
    for j in (2,3):
        yield f'grid{j}',dict(strata=3,shape=j)
    for t in (1,2,3):
        yield f'lower{t}',dict(strata=9,tail=t)
    for t in (1.2,1.45,.8):
        yield f'tilt{t}',dict(tilt=t,strata=3)


def validate(n,m,reps):
    a=load(CACHE/'dev192.npz')
    ref=a['hits'][:,:n].sum(2)/a['n']
    var=ref*(1-ref)*a['n']/(a['n']-1)
    w=panel(2340000)[:,:n].copy()
    method=cfg((.055,.19,.48,.9),(.03,.16,.45,.9),tied=.08,follow=.075,falling=.5,rule=1,split=-6,gain=.2,skip=0)
    start=time.process_time()
    for name,k in designs():
        trial=[]
        for seed in range(2340100,2340100+reps):
            f,u=grid(m,seed,**k)
            pred,work,_,_=run(w,f,[method],weight=u)
            loss=(ref-pred[:,:,0])**2-var/a['n']
            trial.append(loss.mean(1)/(var*2880/(1e4*len(f))).mean(1))
        print(name,np.round(np.mean(trial,0),4),np.round(np.std(trial,0),3),round(time.process_time()-start,2),flush=True)


if __name__=='__main__':
    validate(*map(int,sys.argv[1:]))
