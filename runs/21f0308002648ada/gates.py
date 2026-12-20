"""Exact nonlinear sweep for the isolated high-bin rival (K=1)."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri

from az.native import INT, I32, F64, kernel
from challenge import B, draw
from common import FLAGS, ROOT, archive, copies, persist
from masked import lookup, solve

ARMS = ["mean","frozen","arrival","later","exact","two","secant","minimum"]
COLUMNS = ["delta","v5","gross","hitMSE","uniqueMSE","pieces","signedV5ShapArrival"]
GROUP = ["all","early","late","last"]


def integrate(w,x,rank,lower):
    fn = kernel(__file__,"integrate",(INT,F64,F64,I32,F64,F64),*FLAGS)
    out = np.zeros((len(w),len(x),4,3))
    for weight,r in zip(w,out):
        fn(len(x),weight,x,rank,lower,r)
    assert (out[:,:,:,:2]>=-1e-10).all() and (out[:,:,:,:2]<=1+1e-10).all()
    assert (out[:,:,0,2]==1).all()
    return out


def check_grid(w,x,r,lower,data):
    # Numerical integration by an independent recurrence with literal mask clamping.
    n = 1024
    u = (np.arange(n)+.5)/n
    h = data[:,3,0]
    v = data[:,3,1]
    idx = np.unique(np.r_[np.arange(48),np.flatnonzero((h>0)&(h<1-1e-9))[:48],
                           np.flatnonzero((v>0)&(v<1-1e-9))[:48]])
    model = w[16:272].reshape(16,16)
    worst = 0.
    for i in idx:
        pos,y = r[i,4],r[i,1]
        a,b = ndtr(lower[i]),ndtr(x[i,r[i,3]])
        inputs = np.tile(x[i],(4,n,1))
        inputs[:,:,pos] = ndtri(a+(b-a)*u)
        center = np.zeros(16)
        act = np.zeros((4,n,16))
        for t in range(10):
            center = np.maximum(0.,model @ center+w[:16]*x[i,t])
            c = act @ model.T + w[:16]*inputs[:,:,t,None]
            live = np.arange(4) & (1 if t==pos else 2)
            act = np.where(live[:,None,None],np.maximum(c,0.),c*(center>0))
        logits = act @ w[272:].reshape(10,16).T
        good = (logits.argmax(2)==y).mean(1)
        logits[:,:,pos] = -np.inf
        unique = (logits.argmax(2)==y).mean(1)-good
        error = abs(np.column_stack([good,unique])-data[i,:,:2])
        assert np.all(error <= 2*data[i,:,2,None]/n + 1e-10)
        worst = max(worst,error.max())
    print("Independent grid rows/arm",len(idx)*n,"max error",worst)


def batch(w,seed,audit=False):
    pairs, _, rank, _ = draw(seed)
    x = pairs[0][1]
    rank = rank.astype(np.int32)
    i = np.arange(B)
    f = ndtr(x[i,rank[:,3]])
    low = ndtri(5*f/6)
    data = integrate(w,x,rank,low)
    if audit:
        check_grid(w[0],x,rank,low,data[0])
    mean = lookup(w,x,rank)
    q = np.broadcast_to([.5-1/np.sqrt(12),.5+1/np.sqrt(12)],(B,2)).copy()
    points = []
    for u in q.T:
        z = x.copy()
        z[i,rank[:,4]] = ndtri(f*((5+u)/6))
        points.append(z)
    sec,gh,minimum = solve(w,rank,np.ones(B,np.int32),q,*points,0)
    out = np.concatenate([mean[:,:,None],data[:,:,:,:2],np.stack([gh,sec,minimum],2)],2)
    truth = out[:,:,4:5]
    delta = mean[:,:,None,0]-out[:,:,:,0]
    unique = out[:,:,:,1]-mean[:,:,None,1]
    segments = np.zeros_like(delta)
    segments[:,:,1:5] = data[:,:,:,2]
    arrival = .5*(unique[:,:,2]-unique[:,:,1]+unique[:,:,4]-unique[:,:,3])
    result = np.concatenate([np.stack([delta,unique,abs(delta)],-1),(out-truth)**2,
                             segments[:,:,:,None],np.broadcast_to(arrival[:,:,None,None],(*delta.shape,1))],-1)
    group = [i,rank[:,4]<rank[:,1], rank[:,4]>rank[:,1],rank[:,4]==9]
    return np.stack([result[:,m].sum(1) for m in group],1),np.array([len(i[m]) for m in group])


def acquire(lo,hi,blocks):
    w0 = archive()
    rows = []
    t = process_time()
    for i in range(lo,hi):
        w = copies(w0[i],i)[:2]
        a = [batch(w,[5434700,i,b]) for b in range(blocks)]
        rows.append([np.sum(v,0) for v in zip(*a)])
        if (i+1)%8==0:
            print(i+1,"exact CPU",round(process_time()-t,2))
    vals,n = [np.stack(x) for x in zip(*rows)]
    persist(f"gates{lo}",starts=np.arange(lo,hi),values=vals,n=n,arms=np.array(ARMS),fields=np.array(COLUMNS))


def report():
    from report import bands,ratio
    data = []
    for i in range(0,192,48):
        with np.load(ROOT/f"gates{i}.npz") as z:
            np.testing.assert_array_equal(z["starts"],np.arange(i,i+48))
            data.append((z["values"],z["n"]))
    v,counts = [np.concatenate(a) for a in zip(*data)]
    print("\nK=1 Gaussian halfspace sweep. Each group normalized by its own size. Rows",ARMS)
    print("Columns x1000 except pieces",COLUMNS)
    for j,group in enumerate(GROUP):
        agg = v[:,:,j].sum(0)/counts[:,j].sum()
        agg[:,:,[0,1,2,3,4,6]] *= 1000
        print(group,"N",counts[:,j].sum(),agg)
    t = v[:,:,0]/counts[:,0,None,None,None]*1000
    tests = {".75 exact - frozen V5":.75*t[:,:,4,1]-t[:,:,1,1],
             "frozen - secant MSE":t[:,:,1,3]-t[:,:,6,3],
             "arrival - later V5":t[:,:,2,1]-t[:,:,3,1]}
    bands(tests,5438014,"gate thresholds")
    for j in (1,2,3,5,6,7):
        print(ARMS[j],"net V5 / exact",ratio(t[:,:,j,1],t[:,:,4,1]).round(4))
    print("arrival Shapley fraction of nonlinear V5",ratio(t[:,:,4,6],t[:,:,4,1]-t[:,:,1,1]))
    print("secant / min hit MSE",ratio(t[:,:,6,3],t[:,:,7,3]))


def pilot():
    with np.load(ROOT.parents[1]/"data"/"terminals.npz") as z:
        w = copies(z["W"][0],0,5439070)[:2]
    batch(w,5439071,True)
    t = process_time()
    batch(w,5439072)
    print("exact CPU per 8192 x2",process_time()-t)


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    elif sys.argv[1]=="report":
        report()
    else:
        acquire(*map(int,sys.argv[1:]))
