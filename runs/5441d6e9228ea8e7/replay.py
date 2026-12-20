"""Independent piecewise affine propagation, direct point checks, exact stop boundary stress."""
import sys

import numpy as np
from scipy.special import ndtr, erfc

from az import field, panel
from fast import DIR, CAPS, h, run, pack, all_points, fn, P, I
from check import original, models
from study import evaluate, plan, D, N, reference, weights, digest


def integral(w, x, idx):
    """Keep explicit affine intercept/slope per segment. No inherited-jump updates."""
    a,r,o=field.unpack(w,16,10)
    i,j,k=idx
    c=np.zeros((1,16))
    for t in range(k):
        c=np.maximum(c@r.T+a*x[t],0.)
    d=np.zeros_like(c)
    lo,hi=np.array([x[k]]),np.array([h.HIGH])
    for t in range(k,10):
        c,d=c@r.T,d@r.T
        if t==k:
            d+=a
        else:
            c+=a*x[t]
        roots=np.divide(-c,d,where=d!=0,out=np.full_like(c,np.inf))
        nodes=np.sort(np.column_stack([lo, np.clip(roots,lo[:,None],hi[:,None]),hi]),axis=1)
        seg,pos=np.nonzero(np.diff(nodes)>0)
        lo,hi=nodes[seg,pos],nodes[seg,pos+1]
        active=c[seg]+(.5*(lo+hi))[:,None]*d[seg]>0
        c,d=active*c[seg],active*d[seg]
    c,d=c@o.T,d@o.T
    out=[]
    for p,u,v in ((j,x[k],x[j]),(k,x[j],x[i]),(i,x[i],h.HIGH)):
        intercept=c[:,p,None]-c
        slope=d[:,p,None]-d
        root=np.divide(-intercept,slope,where=slope!=0,out=np.zeros_like(slope))
        lower=np.maximum(np.maximum(u,lo),np.max(np.where(slope>0,root,-np.inf),axis=1))
        upper=np.minimum(np.minimum(v,hi),np.min(np.where(slope<0,root,np.inf),axis=1))
        lose=np.any((slope==0)&((intercept<0)|((intercept==0)&(np.arange(10)<p))),axis=1)
        ok=(upper>lower)&~lose
        out.append(np.sum(ndtr(-lower[ok])-ndtr(-upper[ok])))
    return np.array(out)/(ndtr(-x[k])-ndtr(-h.HIGH))


def flat(w,q):
    a,r,o=field.unpack(w,16,10)
    idx=np.repeat(np.arange(len(q.grid.x)),q.spec[:,0])
    x=q.grid.x[idx].copy()
    x[np.arange(len(x)),q.grid.idx[idx,2]]=q.trial[:,0]
    y,label=panel.choices(w,np.pad(x,((0,-len(x)%32),(0,0))))
    y,label=y[:len(idx)],label[:len(idx)]
    label_changes=np.count_nonzero(label!=q.trial[:,1])
    hit=np.bincount(idx,(y==q.trial[:,1])*q.trial[:,2])
    prev=np.zeros((len(x),16))
    price=np.full(len(idx),12)
    first=np.r_[True,np.diff(idx)>0]
    price[first]+=17
    for t in range(10):
        prev=np.maximum(prev@r.T+x[:,t,None]*a,0)
        if t:
            charge=32+(10 if t==9 else 16)*np.count_nonzero(prev>0,axis=1)
            price+=charge*(first|(t>=q.spec[idx,1]))
    score=prev@o.T
    assert np.all(y==score.argmax(1))
    leaders=np.partition(score,-2,axis=1)[:,-2:]
    margins=np.minimum.reduceat(leaders[:,1]-leaders[:,0],np.flatnonzero(first))
    return hit,np.bincount(idx,price),label_changes,margins


def forced(w, q, raw, ref):
    n=len(raw)//2
    # Select a row before any differing charge so both solvers face the same exact boundary.
    bad=np.flatnonzero(ref!=raw[:,1])
    if len(bad): n=min(n,bad[0]-1)
    if n<2: raise ValueError("forced boundary too early")
    base=q.setup+int(ref[:n].sum())
    for delta in (-1,0,1):
        limited=q._replace(cap=base+delta)
        args=(None,pack(limited)) if q.trial is None else (pack(limited),None)
        _,z,_=run(w,*args)
        y=z[int(q.trial is None)]
        r=np.array(limited.run(w))[[0,1,2,6]]
        np.testing.assert_array_equal(y[1:],r[1:])
        assert y[2]==n-(delta<0) and y[1]==base+delta
    return n


def row_checks(w, cap, seed, full):
    a,b=h.layout(cap,seed)
    p=all_points(cap,seed)
    _,_,(early,late)=run(w,pack(a),pack(b),audit=True)
    _,_,(points,_)=run(w,pack(p),audit=True)
    data=[]
    for name,q,z in zip("ELP",(a,b,p),(early,late,points)):
        hit,price,info=original(w,q)
        err=np.abs(hit-z[:,0])
        changes=np.flatnonzero(price!=z[:,1])
        top=np.argmax(err)
        record=[len(z),len(changes),abs(price-z[:,1]).sum(),(err>1e-5).sum(),
                err.max(),np.sqrt(np.mean(err**2)),top,hit[top],z[top,0]]
        if info is not None:
            rows=np.arange(len(z)) if full else np.unique(np.r_[np.argsort(err)[-16:],changes,
                                                               np.linspace(0,len(z)-1,16,dtype=int)])
            alt=np.array([integral(w,q.grid.x[j],q.grid.idx[j]) for j in rows])
            delta=np.max(abs(info[rows,:3]-alt))
            np.testing.assert_allclose(alt,info[rows,:3],rtol=0,atol=1e-9)
            record+=[len(rows),delta,*np.sum(info[:,5:]!=z[:,3:6],axis=0)]
        else:
            ph,pp,changed,margins=flat(w,q)
            if err.max()>1e-5:
                print("worst point history",name,top,"minimum FP64 top-two gap",margins[top])
            np.testing.assert_allclose(ph,hit,rtol=0,atol=2e-14)
            np.testing.assert_array_equal(pp,price)
            record+=[len(q.trial),changed,0,0,0]
        if full: record.append(forced(w,q,z,price))
        data.append(record)
        print(name,*record,flush=True)
    return np.array(data)


def quick():
    x=np.linspace(-9,9,2**20+1,dtype='f')
    p=np.empty(len(x))
    fn('fast','survival',P,I,P)(x.ctypes.data,len(x),p.ctypes.data)
    err=np.max(abs(p-.5*erfc(x.astype(float)/np.sqrt(2))))
    print('survival vs direct erfc',err)
    assert err<1e-12
    print("columns rows / price changes / sum abs work delta / |drift|>1e-5 / max / RMS / worst index old new")
    print("then independently recomputed rows or points, interval defect or label changes, roots pieces arcs differences, forced n")
    for w in (np.zeros(432),models()[0]+.004*np.random.default_rng(5467000).normal(size=432)):
        row_checks(w,CAPS[0],5467001,True)


def worst(z):
    drift=np.abs(z['est'][...,0]-z['est'][...,4])
    dp=np.abs(z['est'][...,1]-z['est'][...,5])
    stop=(z['stats'][...,:3,2]!=z['original'][...,:3,2]).any(-1)
    worst=set()
    for ar in (drift,dp):
        for k in np.argsort(ar.ravel())[-3:]:
            worst.add(np.unravel_index(k,ar.shape))
    for index in np.argwhere(stop)[:6]: worst.add(tuple(index))
    return sorted(worst)


def replay(check_truth):
    ws=weights()
    with np.load(DIR/'forecast.npz') as file: z=dict(file)
    cases=worst(z)
    cases+= [(i,f,j,(i+f+j)%2) for i in (0,2*D+1,6*D-1) for f in range(2) for j in range(4)]
    for pos,(i,f,j,s) in enumerate(cases):
        seed=5463000+i if f else 5462000
        got=evaluate(ws[i,s],plan(j,seed))
        for name,y in zip(('est','stats','original','pt'),got):
            np.testing.assert_array_equal(y,z[name][i,f,j,s])
        print("exact replay",i,f,j,s,seed,digest(got[0])[:16])
        if pos<len(cases)-24:
            row_checks(ws[i,s],CAPS[j],seed,False)
    for b,w in enumerate(models()):
        row_checks(w+.004*np.random.default_rng(5467010+b).normal(size=432),CAPS[-1],5467020+b,False)
    if check_truth:
        with np.load(DIR/'truth.npz') as f: counts=f['hits']
        for i,s in [(0,1),(D,0),(2*D+2,0),(3*D+3,1),(4*D+4,1),(6*D-1,0)]:
            y=reference(i,s,ws[i,s])
            np.testing.assert_array_equal(y,counts[i,s])
            print('reference replay',i,s,y)
    print("independent checks and forecast replay passed",len(cases))


if __name__=='__main__':
    quick()
    if 'quick' not in sys.argv: replay('full' in sys.argv)
