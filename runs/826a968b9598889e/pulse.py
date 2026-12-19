"""One real teacher pulse on a fresh stream with exactly matched joint label counts."""
import sys

import numpy as np

from base import CUT,POST,ROOT,T,TIMES,digest,panel,read,write
from flow import Point,design,inverse,step
from report import Report,loss,sign
from score import Scores,counts

FILE = ROOT/"pulse.npz"
ARMS = ("Z","N","selected","matched")
AT = (1,*TIMES)


def choices(i,cut,x,y,shuffle):
    j = int(read("sites",i)["j"])
    a,b = (Point(cut[k][0],x) for k in ("A","B"))
    s = np.any(a.open[8:,:,j]!=b.open[8:,:,j],axis=0)
    group = 10*y[0].argmax(1)+y[1].argmax(1)
    if shuffle is None:
        p = np.bincount(group,weights=s)/np.maximum(np.bincount(group),1)
        control = p[group]
    else:
        rng = np.random.default_rng(shuffle)
        control = s.copy()
        for m in np.unique(group):
            ix = np.flatnonzero(group==m)
            control[ix] = rng.permutation(s[ix])
        np.testing.assert_array_equal(np.bincount(group,weights=s),np.bincount(group,weights=control))
    add = y[1]-y[0]
    targets = np.stack([y[0],y[1],y[0]+s[:,None]*add,y[0]+control[:,None]*add])
    np.testing.assert_allclose(targets[2].sum(0),targets[3].sum(0),atol=1e-9)
    return targets, np.array([s.mean(),control.mean(),(s*control).mean()])


def first(i,cut,x,y,shuffle):
    targets, freq = choices(i,cut,x,y,shuffle)
    w = np.stack([cut["A"],cut["B"]])
    traj = []
    grads = []
    for ref in w:
        a = Point(ref[0],x)
        g = np.stack([a.back(a.p-t) for t in targets])
        grads.append(g)
        traj.append(np.stack([step(ref,v,0) for v in g]))
    return w,np.stack(traj,axis=1),np.stack(grads,axis=1),freq


def forecast(i):
    cut,pred = read("cut",i),read("pred",i)
    x,y = design(panel(i,10),13)
    _,after,_,freq = first(i,cut,x,y,None)
    p = inverse(cut["A"][2],CUT)
    motion = []
    for factor in (1.,.73):
        d,m = (after[2,:,:2]-after[3,:,:2]).transpose(1,0,2)
        hist = [np.zeros_like(d),d]
        for t in range(1,T):
            m = .9*m+.1*factor*(d @ pred["h"])
            d = (1-.001*POST[t])*d-POST[t]*p*m/(1-.9**(CUT+t+1))
            hist.append(d)
        motion.append(np.stack(hist,axis=1))
    motion = np.stack(motion)
    return dict(motion=motion,L=(motion[:,1]-motion[:,0]) @ pred["hyp"],freq=freq)


def trial(i):
    import torch
    from flow import labels
    torch.set_num_threads(1)
    cut,pred = read("cut",i),read("lesson",i)
    seed = 2039200-1-i if i<0 else 2033000+i
    rng = torch.Generator().manual_seed(seed)
    gen = 2039300-1-i if i<0 else 2032000+i
    def batch():
        x = torch.randn(1024,10,generator=rng).double().numpy()
        return x,labels(x)
    w,state,g,freq = first(i,cut,*batch(),gen)
    p = inverse(cut["A"][2],CUT)
    dw = state[:,:,0]-w[:,0]
    costs = np.stack([(g**2*p).sum(-1),((g-g[:1])**2*p).sum(-1),
                      (dw**2).sum(-1),((dw-dw[:1])**2).sum(-1)],axis=2)
    hist = [np.broadcast_to(w[:,0],dw.shape),state[:,:,0].copy()]
    for t in range(1,T):
        x,y = batch()
        for pair in state:
            for k in range(2):
                a = Point(pair[k,0],x)
                pair[k] = step(pair[k],a.back(a.p-y[0]),t)
        hist.append(state[:,:,0].copy())
    h = np.stack(hist,axis=2)
    ev = Scores(cut,2039400 if i<0 else 2034000)
    L = ev.L(h)[:,0]
    out = np.empty((2,len(AT),3,4),int)
    rates = np.empty((2,len(AT),5))
    acc = np.empty((2,len(AT),4,2))
    for arm in (0,1):
        for j,t in enumerate(AT):
            base,alln,gate,sham = a = [ev.choice(w) for w in h[:,arm,t]]
            for k in range(2):
                fired = ev.choice(h[3,arm,t]+pred["motion"][k,arm,t])
                out[arm,j,k] = counts(sham,gate,sham,fired)
            out[arm,j,2] = counts(sham,gate,sham,alln)
            rates[arm,j] = [(gate!=sham).mean(),(gate!=base).mean(),(sham!=base).mean(),
                           (alln!=base).mean(),(gate!=alln).mean()]
            acc[arm,j] = [[(v==ev.z).mean(),(v==ev.n).mean()] for v in a]
    return dict(L=L,rates=rates,accuracy=acc,freq=freq,pairs=out,cost=costs)


def collect(ids):
    rows = []
    for i in ids:
        z,q = read("pulse",i),read("lesson",i)
        rows.append(dict(**z,pred=q["L"],expected=q["freq"],hash=np.bytes_(digest(z)),
                         prior=np.bytes_(digest(q))))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


def report(src,dev=False):
    l,q = src["L"],src["pred"]
    d = l[:,2]-l[:,3]
    r = Report(len(d),2039100 if dev else 2031000)
    print("\nP8 ONE BATCH OF ORDINARY TRAINING",digest(src))
    r.line("P8 selected minus matched L1",d[:,1],test=("P8","<",-.015))
    r.line("P8 sign",sign(d[:,1],q[:,0,1]),test=("P8",">",.75))
    r.line("P8 +1..4 selected/matched vs Z",loss(l[:,2,:5],l[:,0,:5]),loss(l[:,3,:5],l[:,0,:5]),
           test=("P8",">",2.))
    r.line("fraction relabeled in either condition",src["freq"][:,0])
    r.line("fraction that overlapped among selected",src["freq"][:,2],src["freq"][:,0])
    r.line("expected relabeled",src["expected"][:,0])
    for j,k in enumerate(ARMS):
        r.line(k+" L(1)",l[:,j,1])
    r.line("forecast gate minus matched L1",q[:,0,1])
    for t in (1,4,8,16):
        for k,name in enumerate(("H",".73H")):
            r.line(name+f" signed +1..{t} /zero",loss(d[:,:t+1],q[:,k,:t+1]),loss(d[:,:t+1]))
    for arm,a in enumerate("AB"):
        cost = src["cost"][:,:,arm]
        for k,name in enumerate(("grad energy","grad contrast","step energy","step contrast")):
            r.line(a+" selected / matched "+name,cost[:,2,k],cost[:,3,k])
        for j,t in enumerate(AT):
            rate=src["rates"][:,arm,j]
            r.line(a+f" +{t} selected vs matched disagreement",rate[:,0])
            r.line(a+f" +{t} selected/matched vs Z disagreement",rate[:,1],rate[:,2])
            for k,name in enumerate("ZN"):
                acc=src["accuracy"][:,arm,j,:,k]
                r.line(a+f" +{t} selected minus matched acc "+name,acc[:,2]-acc[:,3])
            for k,name in enumerate(("H",".73H","full pulse")):
                r.ordered(a+f" +{t} given matched "+name,src["pairs"][:,arm,j,k])
    print("t actual L (Z,all N,selected,matched) predicted selected minus matched (H,.73H)")
    for t in range(T+1):
        print(t,*np.round(l[:,:,t].mean(0),6),*np.round(q[:,:,t].mean(0),6))


if __name__=="__main__":
    mode = sys.argv[1] if len(sys.argv)>1 else "report"
    if mode in ("lesson","pulse"):
        for i in range(*map(int,sys.argv[2:])):
            write(mode,i,**(forecast(i) if mode=="lesson" else trial(i)))
    elif mode=="dev":
        write("lesson",-1,**forecast(-1))
        write("pulse",-1,**trial(-1))
        report(collect([-1]),True)
    elif mode=="collect":
        src=collect(range(128))
        if FILE.exists():
            with np.load(FILE) as f:
                assert digest(dict(f))==digest(src)
        else:
            np.savez_compressed(FILE,**src)
        report(src)
    else:
        with np.load(FILE) as f:
            report(dict(f))
