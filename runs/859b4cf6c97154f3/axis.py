"""Does earlier-class identity carry sufficient credit without the last-vs-old axis?"""
from concurrent.futures import ThreadPoolExecutor
from ctypes import c_int, CDLL
import sys
from time import process_time

import numpy as np

from cohort import OUT, read_frozen, write, data, digest
from design import TAPS, MAIN
from model import CACHE, RNG, F32, batches, NAMES, advance
from score import Panel, IDX
from report import Bootstrap

old=CDLL(str(CACHE/"axis.so")).old_identity
old.argtypes=[F32,c_int,c_int,F32,c_int,c_int,F32]
old.restype=None


def generate(s,j,x):
    allw=[]
    meta=[]
    for mode in range(4):
        w=s.copy()
        out=[]
        last=0
        for t in TAPS:
            y=np.empty((t-last,19),np.float32)
            old(w,8192+last,t-last,x[last:t],mode,int(j),y)
            out.append(w[0].copy())
            nr,no,restored=y[:,16:].T
            rel=abs(restored-nr)/np.maximum(nr,1e-30)
            zero=(no==0)&(nr>0)
            if mode>1:
                assert np.where(zero,0.,rel).max()<3e-6
            meta.append([nr.mean(),no.mean(),restored.mean(),zero.sum(),
                         np.where(zero,0.,rel).max() if mode>1 else 0])
            last=t
        allw.append(out)
    return np.stack(allw),np.array(meta).reshape(4,len(TAPS),5)


def check():
    from design import prepare
    s=prepare(0,True)[1]
    x=batches(RNG(2360500),1024)
    for j in [15,4]:
        ref=advance(s.copy(),8192,x[:1],0,j,details=True)[0,432:].reshape(-1,16).astype(float)
        for k in range(4):
            y=np.empty((1,19),np.float32)
            old(s.copy(),8192,1,x[:1],k,j,y)
            u,v=ref[k%2],ref[k%2+2]
            z=u-v
            desired=v if k<2 else u-z*np.linalg.norm(u)/np.linalg.norm(z)
            np.testing.assert_allclose(y[0,:16],desired,atol=2e-6,rtol=2e-6)
        w,m=generate(s,j,x)
        print("Axis pilot",j,w.shape,"max norm error",m[:,:,-1].max(),"fallback",m[:,:,-2].sum())


def train(start,n):
    cuts=read_frozen()
    timer=process_time()
    def job(i):
        w,m=generate(cuts["s"][i,1],cuts["which8192"][i,0],batches(RNG(2366000+i),1024))
        write(OUT/".cache"/f"axis.{i}.npz",dict(w=w,stats=m))
        return i
    with ThreadPoolExecutor(2) as pool:
        for i in pool.map(job,range(start,start+n)):
            if (i+1)%16==0:
                print(i,"cpu",round(process_time()-timer,2))


def seal():
    rows=[]
    ids=np.arange(64,256)
    for i in ids:
        with np.load(OUT/".cache"/f"axis.{i}.npz") as f:
            rows.append(dict(f))
    payload={k:np.stack([d[k] for d in rows]) for k in rows[0]}
    payload["ids"]=ids
    write(OUT/"axis.npz",payload)
    print("Axis",digest(payload))


def score(audit=False):
    cuts=read_frozen()
    r=data("axis")
    def job(k):
        i=int(r["ids"][k])
        p=Panel((2373000,i,8192))
        return p.table(r["w"][k],cuts["which8192"][i,0])
    with ThreadPoolExecutor(2) as pool:
        values=list(pool.map(job,range(len(r["ids"]))))
    obs=np.stack(values)
    if audit:
        np.testing.assert_array_equal(obs,data("score-axis")["obs"])
        print("Axis scores reproduced",obs.shape)
    else:
        write(OUT/"score-axis.npz",dict(obs=obs))


def report():
    scores=data("score-axis")["obs"]
    r=data("axis")
    ref=data("score-main")["obs"][r["ids"]]
    b=Bootstrap(len(ref),12)
    print("P8 earlier-identity-only rescue at 192 starts",digest(r))
    print("Zero old fallback",r["stats"][:,:, :,3].sum(0).tolist(),"max matched norm error",r["stats"][:,:,:,4].max())
    for tick in [2,4]:
        t=TAPS[tick]
        rows={NAMES[k]:ref[:,i,tick] for i,k in enumerate(MAIN)}
        rows.update({a:scores[:,i,tick] for i,a in enumerate(["LU","LD","OU","OD"])})
        def gap(arm,col):
            return np.stack([rows[arm+s][:,IDX[col]]-rows["N"][:,IDX[col]] for s in "UD"],axis=1)
        def mae(arm):
            return abs(gap(arm,"Q")).mean(1)
        def changes(arm):
            return (gap(arm,"positive")!=0).mean(1)
        b.test(f"P8 |Q| O-B at {t}",mae("O")-mae("B"),.015 if t==64 else None)
        b.test(f"P8 role changes O-B at {t}",changes("O")-changes("B"),.05 if t==1024 else None)
        for k in ("","L","O","V","B","A","S"):
            b.test(f"{k or 'missing'} Q MAE at {t}",mae(k))
            b.test(f"{k or 'missing'} role changes at {t}",changes(k))
            b.test(f"{k or 'missing'} accuracy vs N at {t}",gap(k,"accuracy").mean(1))
            for name in ["H","C","L"]:
                b.test(f"{k or 'missing'} {name} vs N at {t}",gap(k,name).mean(1))
    b.complete()


if __name__=="__main__":
    op=sys.argv[1]
    if op=="train":
        train(int(sys.argv[2]),int(sys.argv[3]))
    else:
        {"check":check,"seal":seal,"score":score,"audit":lambda:score(True),"report":report}[op]()
