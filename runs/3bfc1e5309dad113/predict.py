"""Forecast motions and choose recurrent coordinates before generating any suffix."""
from functools import cache
from time import process_time
import sys

import numpy as np
from az.field import unpack
from force import balanced, force,geometry,ordinary
from choice import forecast
from spec import FIRST,MASKS,R,STEPS,T0,load,rate,save

NAMES = ('full','local','prior','readout','diagonal','adam','raw','directMC','natural',
         'projected','oppositeT','high','low','natHigh','last32','last256','cumulative','weight',
         'ninth','rawLocal','rawPrior','velocity','MCsplit','directHalf','analyticHalf','analytic2',
         'rawN','rawT','negRawT','rawHigh','rawLow','frozen','proportional','feedbackR','localR')


@cache
def draws(dev):
    s=972801 if dev else 973100
    x=balanced(s)
    iid=np.random.default_rng(s+1).normal(size=(len(x),10))
    geom=np.random.default_rng(s+2).normal(size=(8192,10))
    other=balanced(s+3)
    perm=np.random.default_rng(s+4).permutation(256)
    return x,iid,geom,other,perm


def coefficients(lam):
    """Momentum response of each eigenmode to unit constant forcing."""
    # A frozen scaler can put a mode beyond the stability limit. After the
    # first step use its steady-state response there instead of exponential growth.
    fast = lam >= 2*(1+.9)/(.1*rate(T0))
    safe = np.where(fast,0.,lam)
    pos,m=0.,0.
    out=[]
    for t in range(STEPS[-1]):
        eta=rate(T0+t)
        m=.9*m+.1*(1-safe*pos)
        pos=(1-.001*eta)*pos+eta*m
        if t+1==STEPS[len(out)]:
            out.append(np.where(fast,1/np.where(fast,lam,1.),pos) if t else pos)
    return np.stack(out)


class Response:
    def __init__(self,g,p):
        self.p=p
        root=np.sqrt(p)
        a = root[:,None]*g*root
        lam,q=np.linalg.eigh(a)
        self.maximum=lam[-1]
        self.v=root[:,None]*q
        self.lam=lam
        self.h=coefficients(lam)
        self.diag=coefficients(np.diag(a))
        self.direct=coefficients(0.)

    def __call__(self,f):
        return ((f@self.v)[...,None,:]*self.h)@self.v.T


def controls(w,wp,f,mc,other,metric):
    y0,m,v = (u.astype(float) for u in wp['row'])
    pre=1/(np.sqrt(v/(1-.999**T0))+1e-8)
    h=Response(metric,pre)
    prior,local,readout = f
    full = f.sum(0)
    n,hi,lo,nh = mc
    raw=hi+lo
    t=n-raw
    factors = h(f)
    chosen=factors.sum(0)
    tracker = np.zeros((len(NAMES),len(STEPS),256))
    def keep(key,x):
        tracker[NAMES.index(key)]=x[...,R]
    keep('full',chosen)
    for key,x in zip(('prior','local','readout'),factors):
        keep(key,x)
    keep('diagonal',h.diag*pre*full)
    keep('adam',h.direct[:,None]*pre*full)
    keep('raw',full)
    for key,z in zip(('directMC','natural','projected','oppositeT','high','low','natHigh'),
                     [raw,n,t,-t,hi,lo,nh]):
        keep(key,h(z))
    keep('last32',y0-wp['prev'][-1])
    keep('last256',y0-wp['prev'][-2])
    keep('cumulative',y0-wp['init'])
    keep('weight',y0)
    shortcut = np.outer(np.sign(w.Wi)*(w.Wo[8]-w.Wo[:8].mean(0)),w.Wi)
    tracker[NAMES.index('ninth')] = shortcut.ravel()
    keep('rawLocal',local)
    keep('rawPrior',prior)
    keep('velocity',-m*pre)
    for key,z in zip(('MCsplit','directHalf','analyticHalf','analytic2',
         'rawN','rawT','negRawT','rawHigh','rawLow','frozen','proportional','feedbackR','localR'),other):
        keep(key,h(z))
    for key,z in zip(('rawN','rawT','negRawT','rawHigh','rawLow'),(n,t,-t,hi,lo)):
        keep(key,z)
    # Smooth relaxation vs discrete momentum and pressure on R alone.
    keep('frozen',((full@h.v)*h.direct[:,None]/(1+h.direct[:,None]*h.lam))@h.v.T)
    keep('proportional',y0*np.abs(full))
    mask = np.zeros(432)
    mask[R] = 1
    keep('feedbackR',h(prior*mask))
    keep('localR',h(local*mask))
    return h,full,pre,chosen,factors,tracker


def masks(w,full,pre,chosen,perm):
    score = full[R]*chosen[np.searchsorted(STEPS,32),R]
    direct = full[R]**2*pre[R]
    weight = np.abs(w.Wh).ravel()
    readout = np.abs(w.Wi)*w.Wo[:9].std(0)
    power = readout[:,None]*np.abs(w.Wh)/np.linalg.norm(w.Wh,axis=1)[:,None]
    out=np.zeros((len(MASKS),256),bool)
    for k,z in enumerate((-score,score,direct,weight,power.ravel(),perm)):
        out[k,np.argsort(-z,kind='stable')[:16]]=True
    out[-2:]=out[:2]
    return out


def predict(seed,check=False):
    dev=seed<FIRST
    x,iid,geom,other,perm=draws(dev)
    wp=load('fork',seed)
    w=unpack(wp['row'][0].astype(float),16,10)
    d,parts=force(w,x)
    _,alt=force(w,other)
    half=np.arange(len(x))%512<256
    _,small=force(w,x[half])
    metric=geometry(w,geom)
    # Two independent half samples, same total rows as the analytic design.
    mc1,mc2 = [np.mean([ordinary(w,t) for t in np.split(u,9)],axis=0) for u in np.split(iid,2)]
    more = [mc2[1]+mc2[2],mc1[1]+mc1[2],small.sum(0),alt.sum(0)]
    h,f,p,delta,factors,tracker=controls(w,wp,parts,(mc1+mc2)/2,more,metric)
    mask=masks(w,f,p,delta,perm)
    forecast(seed,w,h,parts,mask,check)
    credit = f[R]*delta[:,R]
    direct = h.direct[:,None]*p[R]*f[R]**2
    dose = np.linalg.norm((p[R]*f[R])*mask,axis=1)
    shrink=np.ones(len(mask))
    shrink[-2:]=np.min(dose[:2])/dose[:2]
    pred=(mask*shrink[:,None])@credit.T
    first=(mask*shrink[:,None])@direct.T
    assert np.isfinite(tracker).all() and np.isfinite(pred).all()
    if dev:
        i=np.searchsorted(STEPS,32)
        print('DEV',seed,'D',d,'F norms',np.linalg.norm(parts,axis=1),'max eigenvalue',
              h.maximum,'negative credits',(credit[i]<0).sum())
        print('D factor forecast at 32',factors[:,i]@f,'mask',pred[:,i])
    return save('pred',seed,check,d=d,parts=parts,pre=p,delta=delta,split=factors,
                tracker=tracker,masks=mask,pred=pred,immediate=first,dose=dose,eigen=h.maximum,unstable=(h.lam*.1*rate(T0)>=3.8).sum())


if __name__=='__main__':
    first,count,*args=sys.argv[1:]
    for seed in range(int(first),int(first)+int(count)):
        begin=process_time()
        val=predict(seed,'--check' in args)
        print('pred',seed,val,'CPU',round(process_time()-begin,4),flush=True)
