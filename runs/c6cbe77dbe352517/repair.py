"""Independent follow-up. Give the unshifted network only the two prefix positions."""
from pathlib import Path
import sys

import numpy as np

from assay import Panel, Tally, archive
from features import Frame, same_arc
from phase import F, K, forward, length, unpack
from report import bootstrap, ci

ROOT=Path(__file__).resolve().parent
IDS=range(80,112)


def complex_pairs(z):
    return z[:,::2]+1j*z[:,1::2]


def turn(q,U,goal,step):
    z=complex_pairs(q@U)
    gap=np.angle(complex_pairs(goal)*z.conj())
    dq=z*(np.exp(1j*step*gap)-1)
    return np.stack([dq.real,dq.imag],axis=-1).reshape(len(q),-1)@U.T


def evaluate(w,g,p,seed):
    t=Tally()
    rng=np.random.default_rng(seed)
    q=g.read(forward(w,p.x[:,:K]))
    U,V=g.V[:,:6],g.V[:,6:]
    Q=F.T@F[rng.permutation(K)]
    acts={}
    for name,basis,pos in (("A",U,p.a),("B",V,p.b)):
        goal=F[pos]
        dx=turn(q,basis,goal,.1)
        possible={"right":dx,
                  "away":turn(q,basis,goal,-.1),
                  "mix":turn(q,basis,goal,.1*rng.choice([-1.,1.],size=(len(q),3))),
                  "direction":same_arc(q,basis,goal@basis.T,dx),
                  "permuted":turn(q,basis@Q,goal@Q,.1),
                  "full":turn(q,basis,goal,1.)}
        for arm,d in possible.items():
            if arm not in ("permuted","full"):
                np.testing.assert_allclose(length(d),length(dx),atol=1e-9)
            np.testing.assert_allclose(length(q+d),length(q),atol=1e-9)
            acts[arm]=acts.get(arm,0)+d
        acts[name]=dx
    def logits(h,x):
        return forward(w,x,h)@w[2].T
    # Best remaining logit when a prefix candidate below second is impossible.
    reject=(np.arange(K)[None,:]!=p.a[:,None])&(np.arange(K)[None,:]!=p.b[:,None])
    def mask(z):
        keep=z.copy()
        keep[:,:K][reject]=-np.inf
        return keep.argmax(1)
    baseline=forward(w,p.x[:,:K])
    suffix=[p.x[:,K:],p.high,p.low]
    unedited=[logits(baseline,x) for x in suffix]
    original=[z.argmax(1) for z in unedited]
    answers={"native":original,"mask":[mask(z) for z in unedited]}
    acts["clip"]=acts["right"]
    for name,d in acts.items():
        h=g.write(q+d)
        if name=="clip":
            h=h.clip(min=0)
        t.rate(name+"/negative",(h < -1e-10).any(1))
        t.rate(name+"/dose2",(d*d).sum(1))
        answers[name]=[logits(h,x).argmax(1) for x in suffix]
    c,h,l=original
    good=c==p.y
    for name,(pred,ph,pl) in answers.items():
        ok=pred==p.y
        t.rate(name+"/iid",ok)
        t.rate(name+"/fix",ok,~good)
        t.rate(name+"/cost",~ok,good)
        t.rate(name+"/change",pred!=c)
        t.rate(name+"/H",ph==p.a)
        t.rate(name+"/L",pl==p.b)
        t.rate(name+"/both",(ph==p.a)&(pl==p.b))
        t.rate(name+"/suffix",ok,p.y>=K)
    agreement=[]
    for role,basis,gold,pred,other in (("A",U,p.a,h,p.b),("B",V,p.b,l,p.a)):
        code=complex_pairs(q@basis)
        phase=code/np.maximum(abs(code),1e-15)
        confidence=(phase@complex_pairs(F).conj().T).real
        agreement.append(confidence[np.arange(len(q)),gold])
        err=(pred!=gold)&(pred<K)
        t.rate("guess/"+role+"exact",confidence.argmax(1)==pred,err)
        t.rate("guess/"+role+"other",other==pred,err)
    only=(h==p.a)^(l==p.b)
    t.rate("guess/phase",(agreement[0]>agreement[1])==(h==p.a),only)
    t.rate("guess/alwaysLow",l==p.b,only)
    return t


def summarize(rows,names,age):
    r=bootstrap(names,np.array(rows))
    print("Cohort",len(rows),"step",age)
    print("arm iidAcc fixOnErrors damageOnCorrect change H L both suffix anyNegative preclipDoseSquared")
    for name in ("native","mask","right","away","mix","direction","permuted","full","A","B","clip"):
        keys=["iid","fix","cost","change","H","L","both","suffix","negative","dose2"]
        print(name,*(ci(r[name+"/"+k]) for k in keys if name+"/"+k in r))
    for name in names:
        if name.startswith("guess/"):
            print(name,ci(r[name]))
    if age!=16384:
        return
    for label,left,right,bound in [
        ("P6 iid gain","right/iid","native/iid",.008),("P6 vs away","right/iid","away/iid",.060),
        ("P6 vs mixed","right/iid","mix/iid",.018),("P6 vs full","right/iid","full/iid",.050),
        ("P6 A ahead on H","A/H","B/H",.065),("P6 B ahead on L","B/L","A/L",.10),
        ("P6 H harm","native/H","right/H",.01),("P6 L benefit","right/L","native/L",.065),
        ("P6 direct over phase","direction/iid","right/iid",.003)]:
        delta=r[left]-r[right]
        print(label,ci(delta),">",bound,"pass" if np.quantile(delta[1:],.025)>bound else "MISS")
    for name in ("mask","permuted","clip"):
        print("right minus",name,ci(r["right/iid"]-r[name+"/iid"]))
    totals=np.array(rows).sum(1)
    print("native, correction, away, orientation, mask. IID correct counts, each N=16384")
    for i,z in enumerate(totals):
        print("repairs",1860080+i if len(rows)==32 else i,
              *(int(z[names.index(k+"/iid"),0]) for k in ("native","right","away","direction","mask")))


def score(dev):
    b=np.random.default_rng(1879900 if dev else 1871100).normal(size=(32768,10))
    seeds=(1879901,1879902,1879903) if dev else (1870300,1872210,1872220)
    panels=[Panel(8192,*(s+(5 if dev else 1)*j for s in seeds)) for j in range(2)]
    if not dev:
        weights=np.load(ROOT/"repair.npz")
    for step,age in [(1,4096),(2,16384)]:
        rows=[]
        for i in range(5) if dev else IDS:
            w=archive(i,age) if dev else unpack(weights[str(1860000+i)][step].astype(float))
            g=Frame(w,b,(1879920 if dev else 1875900)+i)
            row=[]
            for j,p in enumerate(panels):
                seed=(1879930 if dev else 1875800)+i
                t=evaluate(w,g,p,np.random.SeedSequence(seed,spawn_key=(j,)))
                row.append(list(t.values()))
            rows.append(row)
        summarize(rows,list(t),age)


if __name__=="__main__":
    args=sys.argv[1:]
    if not args or args==["--dev"]:
        score(bool(args))
    elif args==["pack"]:
        arrays={str(1860000+i):np.load(ROOT/".cache"/f"w{i}.npy") for i in IDS}
        assert all(w.shape==(3,432) and np.isfinite(w).all() for w in arrays.values())
        np.savez_compressed(ROOT/"repair.npz",**arrays)
    else:
        from train import run
        start,end=map(int,args)
        assert 80<=start<end<=112
        for i in range(start,end):
            np.save(ROOT/".cache"/f"w{i}.npy",run(i))
