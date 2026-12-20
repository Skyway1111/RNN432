import sys
import hashlib
from time import perf_counter
import numpy as np
from az import field, panel
from az.estimators import refine, rank
from fast import h, pack, run, all_points, CAPS, DIR

NAMES = ('example','s0','s1','s2','s3','s4')


def models():
    with np.load("data/models.npz") as z:
        return np.stack([np.concatenate([z[f'{name}.{p}'].ravel() for p in ('Wi','Wh','Wo')])
                         for name in NAMES]).astype(float)


def original(w, q):
    g = q.grid
    if q.trial is not None:
        hit, charge = h.points(w, g.x, q.spec, q.trial).T
        return hit, charge, None
    z = refine.sweep(field.unpack(w,16,10), g.x, g.idx, h.HIGH)
    return z[:, :3].sum(1), z[:, 3], z


def audit(w, cap, seed, independent=False, verbose=True):
    a,b = h.layout(int(cap),seed)
    p = all_points(cap, seed)
    t,hz,(ha,hb) = run(w,pack(a),pack(b),audit=True)
    t2,pz,(hp,_) = run(w,pack(p),audit=True)
    stats=[]
    for name,q,z,raw in zip('ELP',(a,b,p),(*hz,pz[0]),(ha,hb,hp)):
        hit,charge,info = original(w,q)
        ref = np.array(q.run(w))[[0,1,2,6]]
        assert z[1]<=q.cap and z[3]<=z[1]
        g = q.grid
        diff = abs(hit-raw[:,0])
        com = np.array([len(hit),np.sum(diff>1e-5),diff.max(),diff.mean(),
                        np.sum(charge!=raw[:,1]),np.abs(charge-raw[:,1]).sum(),*(z-ref)])
        stats.append(com)
        if verbose:
            print(name, "rows, drift>1e-5 max mean, price diffs abs, d_est paid done spent",com)
        if info is not None:
            if verbose: print("event changes", (info[:,5:]!=raw[:,3:6]).sum(0),
                              "max band Δ",np.max(abs(info[:,:3]-raw[:,6:])))
            if independent:
                alt=rank.integrate(field.unpack(w,16,10),g.x,g.idx,high=h.HIGH)
                lo=g.x[np.arange(len(g.x)),g.idx[:,2]]
                tail=h.ndtr(-h.HIGH)/h.ndtr(-lo)
                delta=alt[:,:3]-info[:,:3]*(1-tail[:,None])
                assert np.max(abs(delta[:,:2]))<2e-10
                assert np.all((delta[:,2]>=-2e-10)&(delta[:,2]<=tail+2e-10))
        elif independent:
            rows = np.repeat(np.arange(len(g.x)), q.spec[:, 0])
            x = g.x[rows].copy()
            x[np.arange(len(x)),g.idx[rows,2]]=q.trial[:,0]
            y,label = panel.choices(w,np.pad(x,((0,-len(x)%32),(0,0))))
            np.testing.assert_array_equal(label[:len(x)],q.trial[:,1])
            np.testing.assert_allclose(hit,np.bincount(rows,(y==label)[:len(x)]*q.trial[:,2]),
                                       atol=1e-13,rtol=0)
        n=np.searchsorted(raw[:,1].cumsum(),q.cap-q.setup,side='right')
        assert n==z[2] and z[3]==q.setup+raw[:n,1].sum()
        assert z[1]==(q.cap if n<len(g.x) else z[3])
        expected=np.average(1.-g.tilt[:n]*(1.-raw[:n,0]),weights=g.weight[:n])
        np.testing.assert_allclose(expected,z[0],rtol=0,atol=1e-12)
    return np.array(stats)


def pilot():
    w=models()[0] + np.random.default_rng(5460001).standard_normal(432)*.002
    for cap in CAPS:
        t=perf_counter()
        a,b = h.layout(int(cap),5460000)
        t1=perf_counter()
        e,l = pack(a), pack(b)
        t2=perf_counter()
        p=pack(all_points(cap,5460000))
        print("cap",cap,"prep+pack us", (t1-t)*1e6,(t2-t1)*1e6, "bytes",e.nbytes+l.nbytes)
        for label,x,y,stage in [('H',e,l,0),('E',e,None,0),('prefix',None,l,1),
                                ('layers',None,l,2),('L',None,l,0),('P',p,None,0)]:
            times=[]
            for _ in range(9):
                ns,z,_=run(w,x,y,stage=stage)
                times.append(ns/1000)
            print(label,round(np.median(times),3),z[:,0],z[:,2])
        audit(w,cap,5460000,independent=cap==CAPS[0])


if __name__=='__main__':
    if 'pilot' in sys.argv: pilot()
    else:
        w=models()[0]
        print('models',models().shape,hashlib.sha256(models().tobytes()).hexdigest())
        print(audit(w,CAPS[0],5460000,True))
