from itertools import product
import sys
import numpy as np
from common import CACHE, load, panel
import flow
from explore import cfg, aux, run, cases


def probe():
    kw = dict(rule=1,falling=.45,tied=.045,follow=.045,split=-6)
    c=cases()
    for a in (0,.25,.5,1):
        for b in (0,1):
            for j,ks in enumerate((((.06,.22,.7),(.03,.16,.7)),((.06,.24,.54,.96),(.03,.17,.5,.96)),
                                   ((.043,.15,.37,.75),(.024,.125,.37,.75)),
                                   ((.08,.26,.59,1),(.05,.205,.59,1)),
                                   ((.036,.135,.34,.62,.95),(.026,.106,.31,.62,.95)))):
                c[f'{j} g{a} s{b}']=cfg(*ks,**kw,gain=a,skip=b)
    return c


def compare(c,m=128,ns=64,limit=64):
    f,r=flow.layout(m)
    y=load(CACHE/f'path-{m}-{ns}.npz')
    pr=y['hits'][:,:limit].astype(float)/y['levels']
    z=aux(f)[:,3].repeat(2).astype('d')
    z/=z.sum()
    means=pr@z
    u=load(CACHE/'dev192.npz')
    ref=u['hits'][:,:limit].sum(2)/u['n']
    var=ref*(1-ref)*u['n']/(u['n']-1)
    W=panel(2340000)[:,:limit].copy()
    t,d,nk,_=run(W,f,list(c.values()))
    v=t[:,:,:,None]-means[:,:,None,:]
    dd=np.prod(v,3).mean(1)
    rms=np.sqrt(np.maximum(0,dd))*1000
    bias=v.mean((1,3))*1000
    loss=np.square(t-ref[:,:,None])-var[:,:,None]/u['n']
    cost=d.mean((0,1))/len(f)/1000
    risk=loss.mean(1)/(var[:,:,None]*2880/d).mean(1)
    inner=dd/(var.mean(1)[:,None]*2880/230400000)
    print('setting, cost k/face, two scales of bias & RMS x1e3, inner/230M iid, model/actual iid')
    out=np.column_stack([cost,bias.T,rms.T,inner.T,risk.T])
    for k,a in zip(c,out):
        print(f'{k:16s}', ' '.join(f'{v:6.3f}' for v in a))
    return out

if __name__=='__main__':
    compare(probe(),128,64,int(sys.argv[1]))


def tuned():
    c={}
    for tie,follow in ((.02,.02),(.05,.05),(.1,.08),(1,.14),(1,1)):
        for k,ks in enumerate((((.06,.22,.7),(.03,.16,.7)),((.055,.19,.48,.9),(.03,.16,.45,.9)),
                               ((.045,.145,.37,.7,1.1),(.024,.125,.37,.7,1.1)))):
            for g in (0,.25):
                c[f'{k} t{tie} g{g}']=cfg(*ks,tied=tie,follow=follow,falling=.5,rule=1,
                                      split=-6,gain=g,skip=0)
    return c
