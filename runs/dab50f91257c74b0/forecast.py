"""Blind numerical forecasts. No reference data or benchmark labels are read."""
import sys
from functools import cache
from time import process_time

import numpy as np

import gap
import refine
from az.estimators import rank
from common import CAPS, CACHE, GAP, GROUPS, LEVEL, NS, RANK, ROOT, dev, digest, sha, stack, weights, write
from controls import points, stagger

METHOD = ("refined","rank","gap","plain","stagger","lattice","denseq","sobol","raw",
          "three","frozen","terminal","straight","open","fixed","secant")
INDEX = {k:j for j,k in enumerate(METHOD)}
SLOT = (3,8)
WIDE = (2,4,8)
LABEL = ("refined","gap","plain")


def role(p,q,r):
    k=np.maximum.reduce([p,q,r])
    return (k-2)*3+2*(p==k)+(q==k)


def context_loss(idx, loss):
    i,j,k=idx.T
    tags=np.stack([role(i,j,k),role(i,k,j),role(k,i,j)],1)
    return np.bincount(tags.ravel(),loss.ravel(),minlength=24)


@cache
def rays(cap):
    f,r=gap.geometry(gap.multiplicity(cap))
    a,b,c,up=f[:,10:14].T.astype(int)
    q=np.stack([a,b],1)
    p=np.where(up[:,None],q[:,::-1],c[:,None])
    t=np.where(up[:,None],c[:,None],q[:,::-1])
    return f,r,p.ravel(),q.ravel(),t.ravel()


def anchor(w,cap):
    f,_,p,q,_=rays(cap)
    h=np.zeros((len(f),16))
    for x in f[:,:10].T:
        h=np.maximum(0.,h@w.Wh.T+x[:,None]*w.Wi)
    y=h@w.Wo.T
    winner=y.argmax(1)
    lead=np.sort(y,1)[:,-1]-np.sort(y,1)[:,-2]
    span=np.ptp(y,axis=1)
    won=winner.repeat(2)==q
    lim=np.where((f[:,13]==0).repeat(2)&(p<q),.01,.02)
    safe=won & (lead.repeat(2)>lim*span.repeat(2))
    return won.astype(np.int8)+safe


def pulse(w):
    u=np.maximum(0.,w.Wi)
    z=[]
    for _ in range(9):
        pre=w.Wh@u
        z.append(-pre/np.where(w.Wi==0,np.nan,w.Wi))
        u=np.maximum(0.,pre)
    a=np.sqrt(np.mean((np.asarray(z)-1.)**2,axis=0))
    k=np.nanargmin(a)
    return np.array([k,np.sign(w.Wi[k]),a[k]])


def count_gap(s,mode):
    shifts=sum(s[5:8])
    c=2048+3506*s[10]-16*s[19]+s[14]+s[15]+s[17]
    if mode in (gap.PRIMARY,gap.NO_SPLIT,gap.SECANT):
        c+=16*(s[8]+s[13])+372*shifts+36*s[8]+10*s[11]+16*s[12]
    else:
        c+=288*s[8]+348*shifts
    assert c==s[0],(c,s)
    # Unskip tie columns and charge all columns when building transfer matrices.
    return c+16*s[19]+(2048*16+144*64+4096+400*min(64,s[10])-s[14] if s[14] else 0)


@cache
def chord(cap):
    f,r=gap.geometry(gap.multiplicity(cap))
    f=f.copy()
    f[:,21:]=1.
    return f,r


def predict(w, terminal=True, wide=False, detail=False, layouts_test=True):
    from az.estimators import race_local
    flat=w.flat()
    spec=gap.pack(w)
    record=np.full((len(CAPS),len(METHOD),3),np.nan)
    counts=np.zeros((len(CAPS),11),np.int32)
    charges=np.zeros((len(CAPS),2,20),np.int32)
    missing=np.full((2,len(LABEL),24),np.nan)
    extra=np.full((len(CAPS),len(WIDE),3),np.nan)
    orient=np.full((4,1710),np.nan)
    layouts=np.full((2,8),np.nan)
    for b in RANK:
        if not terminal and b not in (0,1,2,3,6,8):
            continue
        cap=int(CAPS[b])
        n=cap//LEVEL
        x,idx,_,size,f,hi=refine.grid(n)
        y,c,meta,a=refine.solve(w,cap,detail=True)
        counts[b,:6]=meta[:6]
        done,total,dense,roots,pieces,arcs,raw=meta
        record[b,INDEX["refined"]]=y,c,dense if done==total else np.nan
        record[b,INDEX["raw"]]=raw,c,dense if done==total else np.nan
        assert 0<=y<=1+1e-10 and c<=cap
        if b in SLOT:
            v=f[:done]
            fail=v*(size[:done]-a[:done,:3])/(v*size[:done]).sum()
            miss=context_loss(idx[:done],fail)
            np.testing.assert_allclose(1-miss.sum(),y,atol=1e-12)
            missing[SLOT.index(b),0]=miss
        if terminal or b<=3 or b==6:
            y,c,info=rank.solve(w,cap)
            counts[b,6:]=info[:5]
            assert 0<=y<=1+1e-10 and c<=cap
            record[b,INDEX["rank"]]=y,c,info[2] if info[0]==info[1] else np.nan
        if terminal or b in (0,2,3,6,8):
            record[b,INDEX["stagger"]]=stagger(flat,n)
            for kind in ("lattice","denseq","sobol"):
                record[b,INDEX[kind]]=points(flat,cap,kind)
        if b==3 or (terminal and b in (0,1,2)):
            for mode in ("three","frozen","terminal"):
                z=rank.integrate(w,x,idx,mode=mode,high=hi)
                setup=refine.SETUP+refine.LINE*len(x)
                record[b,INDEX[mode]]=(f*z[:,:3]).sum(),setup+z[:,3].sum(),setup+z[:,4].sum()
            y,c=race_local.solve(w,n,"secant")
            record[b,INDEX["secant"]]=y,c,np.nan
        if wide:
            for j,t in enumerate(WIDE):
                extra[b,j]=points(flat,cap*t,"lattice")
            if b in SLOT and layouts_test:
                for j in range(8):
                    layouts[SLOT.index(b),j]=refine.solve(w,cap,seed=2245100+j)[0]
    for b in GAP:
        if not terminal and b not in (0,1,2,3,6):
            continue
        cap=int(CAPS[b])
        f,r,p,q,t=rays(cap)
        modes=[("gap",gap.PRIMARY),("plain",gap.NO_SPLIT)]
        if b<=3:
            modes.append(("straight",gap.SECANT))
        if b==3:
            modes.extend([("open",gap.NO_SPLIT),("fixed",gap.FROZEN)])
        for j,(name,mode) in enumerate(modes):
            budget=100_000_000 if name in ("open","fixed") else cap
            args=chord(cap) if name=="straight" else (f,r)
            y,s,z=gap.predict(spec,*args,budget,mode,probs=b==3)
            dense=count_gap(s.astype(np.int64),mode)
            record[b,INDEX[name]]=y,s[0],dense
            if j<2:
                charges[b,j]=s
                if b==3:
                    missing[0,j+1]=np.bincount(role(p,q,t),weights=(1-z)/len(z),minlength=24)
                    np.testing.assert_allclose(1-missing[0,j+1].sum(),y,atol=1e-12)
            if detail and b==3 and name in ("gap","plain","open"):
                orient[("gap","plain","open").index(name)]=z
    if detail:
        orient[-1]=anchor(w,int(CAPS[3]))
        assert np.isfinite(orient).all()
        assert (orient[-1]>0).sum()==charges[3,1,1]
        assert (orient[-1]==1).sum()==charges[3,1,2]
    assert np.isfinite(record[:,INDEX["refined"],0][list(RANK) if terminal else [0,1,2,3,6,8]]).all()
    return dict(model=sha(flat), table=record, counts=counts, charges=charges, miss=missing,
                pulse=pulse(w), wide=extra, layout=layouts, orient=orient if detail else np.zeros(0))


def profile():
    import resource
    for i in range(4):
        start=process_time()
        term=i!=3
        out=predict(dev(i),terminal=term,wide=(i==1),detail=True)
        print("dev",i,"terminal",term,"CPU",process_time()-start,
              "maxrss",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "counts",out["counts"][:,0])
    print("CPU",process_time())


def run(g):
    start=process_time()
    results=[]
    for i in range(NS[g]):
        results.append(predict(weights(g,i),g<3,g==1,GROUPS[g][1]==.002,i<64))
        if i%32==31:
            print(g,i+1,"CPU",round(process_time()-start,2),flush=True)
    out=stack(results)
    write(ROOT/f"pred{g:02}.npz",**out)
    print("locked",g,GROUPS[g],digest(out),flush=True)


if __name__=="__main__":
    if sys.argv[1]=="dev":
        profile()
    else:
        for g in map(int,sys.argv[1:]):
            run(g)
