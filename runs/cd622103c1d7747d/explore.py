import sys
import time
from functools import cache
import numpy as np
from scipy.special import erfc, erfcx, ndtr
from common import CACHE, CAPS, I, P, fn, load, panel
import flow

_explore = fn('explore', 'explore', [P,P,P,I,P,I,P,P])


def aux(f):
    x,y,z,s = f[:,10:14].astype(int).T
    i = np.arange(len(f))
    v = f[i,x].astype(float)
    c = f[i,z].astype(float)
    m = np.where(s, v, c)
    a = (2*m+v)/np.sqrt(10)
    h = np.exp(-v*v/2) / (np.sqrt(2*np.pi)*ndtr(-v))
    L = np.sqrt(np.pi/10) * erfcx(a)
    return np.stack([a, 1/erfc(a), 3*L, 3*L*h],1).astype('f')


def cfg(lo=(.06,.22,.7), hi=(.03,.16,.7), tied=.02, follow=.01, falling=0., split=0., skip=1, rule=0, gain=0., decay=0.):
    assert len(lo)==len(hi)<=6
    return np.array([*lo,*([0]*(6-len(lo))),*hi,*([0]*(6-len(hi))),
                     len(lo), tied,follow,falling,split,skip,gain,decay,rule],np.float32)


def run(w, f, cf, rays=False, weight=1.):
    a=aux(f)
    a[:,3]*=weight
    cs=np.ascontiguousarray(cf,dtype=np.float32)
    assert cs.shape==(len(cf),21)
    sz=w.shape[:-1]
    v=np.zeros((*sz,len(cf),4))
    u=np.empty((*sz,2*len(f),len(cf),3),'f') if rays else None
    for i in np.ndindex(sz):
        _explore(w[i].ctypes.data,f.ctypes.data,a.ctypes.data,len(f),cs.ctypes.data,len(cs),v[i].ctypes.data,
                 None if u is None else u[i].ctypes.data)
    miss,b,checks,work=np.moveaxis(v,-1,0)
    return 1-miss/b, 2048+3616*len(f)+work,checks/(2*len(f)),u


def clip(v):
    k=np.array([1,2,3,4,5,6])
    return tuple(v[:3]), tuple(v[6:9]), tuple(v[13:18]), v[20]


def cases():
    return dict(base=cfg(), noearly=cfg(tied=10,follow=10,skip=-1),
                watch=cfg(tied=10), all2=cfg(tied=10,follow=10),
                all2a=cfg(tied=10,follow=.035), follow=cfg(follow=.035),
                falling=cfg(falling=.55), any=cfg(falling=.55,rule=1),
                knot1=cfg(split=1), knot2=cfg(split=2), half=cfg(split=-3),
                allrec=cfg(tied=10,follow=.08,falling=.9,split=3,rule=1),
                allmid=cfg(tied=10,follow=.08,falling=.9,split=-3,rule=1),
                tight=cfg((.04,.145,.32,.65,1),(.02,.1,.32,.65,1),1,.08,.9,3,2,1),
                dense=cfg((.023,.073,.155,.31,.62,1),(.017,.065,.145,.31,.62,1),10,10,1,6,-1))


def main(m,n):
    t = time.process_time()
    f,r=flow.layout(m)
    a=aux(f)
    print('upper mass', f[:,13]@a[:,3]/a[:,3].sum(),'E(weight)',a[:,3].mean(),a[:,3].std())
    cf=cases()
    w=panel(2340000)[:,:n].copy()
    y,work,nk,u=run(w,f,list(cf.values()))
    obs=load(CACHE/'dev192.npz') if (CACHE/'dev192.npz').exists() else None
    a=flow.eval_set(w,f,r,2**30)[0]
    print('CPU s', round(time.process_time()-t,3), 'shifts/ray, kops/face, bias vs last, RMSE vs last (1e-3), budget-matched iid')
    for name,p,wk,nsh in zip([*cf,'#1750'],[*np.moveaxis(y,-1,0),a],[*np.moveaxis(work,-1,0),np.full_like(a,9000*len(f))],[*np.moveaxis(nk,-1,0),a]):
        d=(p-y[:,:,-1])*1000
        row = [nsh.mean(),wk.mean()/len(f)/1e3,*d.mean(1),*np.sqrt((d*d).mean(1))]
        if obs is not None:
            R=obs['n']
            ref=obs['hits'][:,:n].sum(2)/R
            z=ref*(1-ref)*R/(R-1)
            loss=(p-ref)**2-z/R
            row.extend([*(loss.mean(1)/(z*2880/wk).mean(1)),*((p-ref)*1000).mean(1)])
        print(f'{name:12}', np.round(row,4))
    print('dev cpu',time.process_time()-t)

if __name__=='__main__':
    main(*map(int,sys.argv[1:]))
