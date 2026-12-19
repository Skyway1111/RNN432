"""Post hoc, separate panels. Hold role information and per-trial edit size fixed."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import block_diag

from assay import archive, Panel, Tally
from features import Frame, same_arc, swaps
from phase import ANGLE, K, angle_matrix, delta, forward, length, matched, permute_matrix, unpack
from report import bootstrap, ci

ROOT=Path(__file__).resolve().parent


def haar(rng,n):
    Q,R=np.linalg.qr(rng.normal(size=(n,n)))
    return Q*np.sign(R.diagonal())


def within(q,space,change,target):
    u=(change@space)@space.T
    dx=same_arc(q,space,u,target)
    assert abs(length(dx)-length(target)).max()<1e-7
    assert abs(length(q+dx)-length(q)).max()<1e-7
    return dx


def measure(w,g,p,rng):
    t=Tally()
    z=forward(w,p.x[:,:K])
    q=g.read(z)
    A,B=g.V[:,:6],g.V[:,6:]
    x=p.x[:,K:]
    def play(h,tail=x):
        return (forward(w,tail,h)@w[2].T).argmax(1)
    def win(dx,tail=x):
        return play(g.write(q+dx),tail)
    logits=forward(w,x,z)@w[2].T
    c=logits.argmax(1)
    def linear(dx):
        diff=dx@g.unwhite.T
        orig=z
        for token in x.T:
            orig=np.maximum(orig@w[1].T+token[:,None]*w[0],0)
            diff=(diff@w[1].T)*(orig>0)
        return (logits+diff@w[2].T).argmax(1)
    def score(key,pred,star,label):
        mask=c!=star
        right=pred==star
        t.rate(key+"/changed",right,mask)
        t.rate(key+"/error",right,mask&(label!=star))
        t.rate(key+"/same",right,~mask)
        t.add(key+"/F1",2*(right&mask).sum(),mask.sum()+(pred!=c).sum())
    # Compare pure rotations at equal chord, including the two single-role edits.
    for d in (1,-1):
        target=forward(w,np.roll(p.x[:,:K],d,axis=1))
        star=play(target)
        y=np.where(p.y<K,(p.y+d)%K,p.y)
        R=angle_matrix(d*ANGLE)
        spaces=[g.U,g.V,g.two_moments]
        edits=[delta(q,u,np.kron(np.eye(u.shape[1]//6),R)) for u in spaces]
        size=np.minimum.reduce([length(v) for v in edits])
        t.rate("shift/size2",size*size)
        for name,U,dx in zip(["input","rank","quadratic"],spaces,edits):
            score("shift/"+name,win(within(q,U,dx,size)),star,y)
            if name=="rank":
                score("shift/rankRaw",win(dx),star,y)
                score("shift/rankFrozen",linear(dx),star,y)
        score("shift/fullFrozen",linear(g.read(target)-q),star,y)
        old=[play(z,tail) for tail in (p.high,p.low)]
        ref=[play(target,tail) for tail in (p.high,p.low)]
        moved=(ref[0]!=old[0])&(ref[1]!=old[1])
        t.rate("joint/changed",moved)
        a,b=delta(q,A,R),delta(q,B,R)
        size=np.minimum(length(a),length(b))
        for name,U,dx in [("A",A,a),("B",B,b)]:
            dq=within(q,U,dx,size)
            for letter,tail,goal in zip(("H","L"),(p.high,p.low),ref):
                t.rate("joint/"+name+letter, win(dq,tail)==goal, moved)
    # True fixed-label donor. Test if Fourier coordinates help above keeping roles.
    from_h=forward(w,p.donor)
    star=play(from_h)
    donor=g.read(from_h)
    D=donor-q
    phase=swaps(q,donor,g.V)[0]
    da,db=length(phase@A),length(phase@B)
    def roles(dx):
        return within(q,A,dx,da)+within(q,B,dx,db)
    controls={"phase":win(phase),"perRole":win(roles(D)),
              "all":win(within(q,np.eye(16),D,phase)),
              "frozen":linear(D),"frozenDose":linear(matched(D,phase)),
              "phaseFrozen":linear(phase),"runner":np.argsort(-logits,axis=1)[:,1]}
    for name,pred in controls.items():
        score("donor/"+name,pred,star,p.y)
    for _ in range(4):
        rot=rng.uniform(0,2*np.pi)
        M=np.kron(np.array([[np.cos(rot),-np.sin(rot)],[np.sin(rot),np.cos(rot)]]), np.eye(6))
        perm=permute_matrix(rng.permutation(K))
        Q=haar(rng,6)
        for name,R in (("allHaar",haar(rng,12)),("roleHaar",block_diag(Q,Q)),
                       ("perm",block_diag(perm,perm)),("mixRoles",M)):
            dx=swaps(q,donor,g.V@R)[0]
            score("donor/"+name,win(dx),star,p.y)
            score("donor/"+name+"Match",win(roles(dx)),star,p.y)
    return t


if __name__=="__main__":
    dev="--dev" in sys.argv
    n=5 if dev else 80
    if not dev:
        weights=np.load(ROOT/"ordinary.npz")
    b=np.random.default_rng(1879810 if dev else 1871001).normal(size=(32768,10))
    seeds=(1879812,1879814,1879816) if dev else (1870200,1872150,1872160)
    panels=[Panel(8192,*(k+j for k in seeds)) for j in range(2)]
    rows=[]
    for i in range(n):
        w=archive(i,16384) if dev else unpack(weights[str(1860000+i)][2].astype(float))
        seed=(1879830 if dev else 1875500)+i
        g=Frame(w,b,seed)
        row=[]
        for p in panels:
            t=measure(w,g,p,np.random.default_rng(seed))
            row.append(list(t.values()))
        rows.append(row)
    v=bootstrap(list(t),np.array(rows))
    print("Exploratory matching at 16384, two separate panels. Equal chord size squared",ci(v["shift/size2"]))
    for name in ("changed","AH","BH","AL","BL"):
        print("paired",name,ci(v["joint/"+name]))
    print("paired A/B interaction at equal dose",ci(v["joint/AH"]-v["joint/BH"]-v["joint/AL"]+v["joint/BL"]))
    print("arm changedRecall changedWrongRecall preservation F1 deltaFromReferenceOnWrong (arm minus matched rank or phase)")
    for key in v:
        if key.endswith("/F1"):
            name=key[:-3]
            alt="shift/rank" if name.startswith("shift/") else "donor/phase"
            print(name,*(ci(v[name+"/"+j]) for j in ["changed","error","same","F1"]),ci(v[name+"/error"]-v[alt+"/error"]))
    print("rank minus input matched",ci(v["shift/rank/changed"]-v["shift/input/changed"]))
    print("rank minus quadratic matched",ci(v["shift/rank/changed"]-v["shift/quadratic/changed"]))
