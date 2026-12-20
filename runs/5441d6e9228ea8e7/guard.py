"""Close point scores are a numerical weak spot. Retry those histories in the original kernel."""
import ctypes as ct
import sys
from time import process_time
from functools import cache

import numpy as np
from fast import DIR, P, I, L, CAPS, fn, h, all_points, pack, run
from controls import Original, timed_weights, pin, load_ticks
from study import SCALES, weights, models


class Context(ct.Structure):
    _fields_=[(k,P) for k in 'w x trial spec offset'.split()]+[('n',L),('work',L)]


@cache
def kernel():
    return fn('guard','guarded',P,P,P,P,P,P,I,P)


class Guarded:
    def __init__(self, q):
        self.q=q
        self.offset=(np.cumsum(q.spec[:,0])-q.spec[:,0]).astype('i')
        self.p=pack(q)
        self.orig=(q.grid.x,q.trial,q.spec,self.offset)
        count=np.bincount(q.grid.idx[:,2],minlength=10)[2:]
        self.checks=int(((count+15)//16*16)@h.POINTS*31)

    def __call__(self,w,late=None):
        z=np.zeros((2,4))
        info=Context(w.ctypes.data,*(a.ctypes.data for a in self.orig),0,0)
        ns=kernel()(info.w,self.p.ctypes.data,None if late is None else late.ctypes.data,
                    z.ctypes.data,None,None,0,ct.byref(info))
        assert ns>0
        return ns,z,info.n,info.work+self.checks


def grid(j,seed):
    e,l=h.layout(CAPS[j],seed)
    p=all_points(CAPS[j],seed)
    return Guarded(e),pack(l),Guarded(p),Original(e,l,p)


def one(w,g,r=None):
    e,l,p,original=g
    if r is None:
        _,h0,_=run(w,e.p,l)
        _,p0,_=run(w,p.p)
        _,ref=original(w)
        r=np.array([h.combine(*h0)[0],p0[0,0],h.combine(*ref[:2])[0],ref[2,0],
                    *ref[:,2],h0[1,0]])
    _,ha,hn,hw=e(w,l)
    _,pa,pn,pw=p(w)
    assert ha[1,0]==r[7],(ha[1,0],r[7])
    return np.array([*r[:4],h.combine(*ha)[0],pa[0,0],hn,pn,hw,pw,*[len(q.q.grid.x) for q in (e,p)],
                     *(np.r_[ha[:,2],pa[0,2]]-r[4:7])])


def summary(z):
    print("queries",len(z),'retry histories E, P / planned; overhead proxy incl tests',z[:,6:8].sum(0),
          z[:,10:12].sum(0),z[:,8:10].sum(0).astype('i8'),'stop changes',np.sum(z[:,12:]!=0,0))
    for label,pred in [('original',z[:,:2]),('guarded',z[:,4:6])]:
        e=abs(pred-z[:,2:4])
        print(label,'RMS max p99.9 H,P',np.sqrt(np.mean(e*e,0)),e.max(0),np.quantile(e,.999,axis=0))


def clocks(quick):
    before=load_ticks()
    plans=[grid(j,5469301) for j in range(4)]
    cpu=pin(before)
    ws=timed_weights(5469302)
    g=np.random.default_rng(5469300)
    t=np.empty((4,len(ws),1 if quick else 7,4))
    for j,(e,l,p,orig) in enumerate(plans):
        for k in range(t.shape[2]):
            for i in g.permutation(len(ws)):
                w=ws[i]
                for m in g.permutation(4):
                    t[j,i,k,m]=(lambda:run(w,e.p,l),lambda:e(w,l),
                                lambda:run(w,p.p),lambda:p(w))[m]()[0]
        tm=np.median(np.median(t[j],1),0)
        print("clock",CAPS[j],tm/1e3,"guarded/base H,P",tm[1::2]/tm[::2],
              "extra advice bytes",*[sum(a.nbytes for a in q.orig) for q in (e,p)],flush=True)
    return cpu,t


def study(quick):
    cpu,t=clocks(quick)
    ws=weights()
    with np.load(DIR/'forecast.npz') as data:
        est,base,stats=data['est'],data['original'],data['stats']
    fixed=[grid(j,5462000) for j in range(4)]
    main=[]
    for i in ([80,179,183,201,284,571] if quick else range(len(ws))):
        for f in (0,1):
            for j in range(4):
                q=grid(j,5463000+i) if f else fixed[j]
                for s,w in enumerate(ws[i]):
                    ix=i,f,j,s
                    r=np.r_[est[ix][[0,1,4,5]],base[ix][:,2],stats[ix][1,0]]
                    main.append(one(w,q,r))
        if (i+1)%128==0: print("through",i,"cpu",process_time(),flush=True)
    print("existing"); summary(np.array(main))
    fresh=[]
    for b,w in enumerate(models()):
        for j,eps in enumerate(np.random.default_rng(5469000+b).normal(size=(1 if quick else 16,432))):
            for k in range(4):
                q=grid(k,5469100+16*b+j)
                for scale in SCALES:
                    fresh.append(one(w+scale*eps,q))
    print("new development"); summary(np.array(fresh))
    if not quick: np.savez_compressed(DIR/'guard.npz',core=cpu,t=t,main=main,fresh=fresh)


if __name__=='__main__':
    study('quick' in sys.argv)
