"""Shared streams, mask controls, slot-specific credit and matched doses."""
from time import process_time

import numpy as np
from scipy.special import ndtr

from model import RNG, P, NAMES, advance, batches, hidden, matrices


def identify(w,x):
    a,r,o = matrices(w.astype(float))
    h,_ = hidden(w,x)
    prev = np.zeros_like(x.T)
    prev[1:] = np.maximum.accumulate(np.maximum(x[:,:9].T,0),axis=0)
    # Divide each gate by its input strength, and compare all ten uses.
    scale = np.where(a==0,1,a)
    target = np.maximum(x.T-prev,0)
    inc = ((h[1:]/scale-target[...,None])**2).mean((0,1))
    tr = -h[:-1]@r.T/scale
    err = ((tr-prev[...,None])**2).mean((0,1))
    positive = np.where(a>0,inc,np.inf)
    both = np.where(a!=0,err,np.inf)
    best = np.argsort(positive,kind="stable")
    return int(best[0]), int(both.argmin()), int(best[1])


def forecast(s,j,seed,block=1,n=256,steps=1024,modes=(0,15,16),age=8192):
    """Integrated final-input credit on independent compressed updates."""
    q=batches(RNG(seed),steps//block,n)
    out=[]
    for k in modes:
        u=s.copy()
        record=[]
        last=0
        for t in (64,1024):
            if t<=steps:
                advance(u,age+last,q[last//block:t//block],k,j,block=block)
                record.append(u[0].copy())
                last=t
        out.append(record)
    return np.array(out)


def fork(s,j,q,modes,taps=(1,16,64,256,1024),age=8192):
    # Native run first, then the U and D donors. All other arms read these references.
    assert list(modes[:3])==[0,1,2] and len(q)==taps[-1]
    mask=np.empty((len(q),q.shape[-1]//16),np.uint16)
    dose=np.zeros((2,len(q)),np.float32)
    donor=np.empty_like(dose)
    models=[]
    stats=[]
    end=[]
    dose_error=[]
    for k in modes:
        z=s.copy()
        rows=[]
        ms=[]
        last=0
        for t in taps:
            source = (donor if k in (23,24) else dose)[(k+1)%2,last:t]
            step = advance(z,age+last,q[last:t],k,j,mask=mask[last:t],dose=source,details=True)
            r=step[:,P:].reshape(-1,8,16)
            length=np.linalg.norm(r,axis=-1)
            if k in (1,2):
                source[:]=length[:,-1]
                donor[k-1,last:t]=np.copysign(source,r[:,-1].sum(1))
            if k in (11,12,13,14,19,20,23,24):
                rel=abs(length[:,-1]-abs(source))/np.maximum(abs(source),1e-20)
                dose_error.append(rel.max())
            a=r[:,(k+1)%2] if k else r[:,0]*0
            restored=a-r[:,-1]
            if k in (5,6,7,8,17,18):
                ref=np.linalg.norm(a,axis=-1)
                rel=abs(np.linalg.norm(restored,axis=-1)-ref)/np.maximum(ref,1e-20)
                dose_error.append(rel.max())
            rec=np.linalg.norm(restored,axis=-1)
            removed=length[:,-1]
            rows.append(np.r_[length.mean(0),np.mean(removed**2),np.mean(rec),
                              np.mean(rec**2),np.mean(a.sum(1)),np.mean(removed==0)])
            ms.append(z[0].copy())
            last=t
        models.append(ms)
        stats.append(rows)
        end.append(z)
    worst=max(dose_error,default=0.)
    assert worst<3e-6, worst
    return np.array(models), np.array(stats), np.array(end), worst, donor
