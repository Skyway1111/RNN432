"""Live matched forks. The only treatments change the loss gradient."""
import sys

import numpy as np

from base import A, R, O, D, END, read, seed, write
from flow import Point, inputs, inv, project, step
from lesson import triple
from predict import STOPS

ARMS = ("V","I","E","A","R","O","F","H9","S","Q","C","T","M","M10","M9","X","B","K","U","TF","TH","J","Jn")
REP = ("V","C","M")
RELEASE = ("V","C")
LATE = (144,256)
MASKS = {"M":slice(10),"M10":slice(9,10),"M9":slice(8,10)}


def masks(name,live,ref):
    if name not in MASKS:
        return live.masks
    idx = MASKS[name]
    m = live.masks.copy()
    m[idx] = ref.masks[idx]
    return m


def edit(name,b,y,T,ref,P,coin,baseline,mean):
    m = masks(name,b,ref)
    g = b.ce(y,m)
    if name=="X":
        return g,baseline
    if name=="U":
        return g,mean
    if name in ("I","E","B","K","T"):
        return g,b.force(T,name)
    if name in ("F","H9","TF","TH","J","Jn"):
        f,last = b.force(T,"T" if name[0]=="T" else "V",split=True)
        out = np.zeros_like(f)
        old = f[R]-last
        if name[0]=="J":
            out[R] = last-old
            if name=="Jn":
                size = (P*out)@out
                if size>0:
                    out *= np.sqrt(((P[R]*f[R])@f[R])/size)
        else:
            out[R] = last if name in ("F","TF") else old
        return g,out
    f = b.force(T,masks=m)
    if name in ("A","R","O"):
        k = {"A":A,"R":R,"O":O}[name]
        out = np.zeros_like(f)
        out[k] = f[k]
        return g,out
    if name=="S":
        return g,project(f,g,P)
    if name=="Q":
        return g,f-project(f,g,P)
    if name=="C":
        return g,coin*f
    assert name=="V" or name in MASKS
    return g,f


def signs(i):
    return np.random.default_rng(seed(i,4)).permutation(np.tile([1,-1],END//2))


def trial(i,stream=2):
    arms = ARMS if stream==2 else REP
    late = LATE if stream==2 else ()
    ordinary = read("start",i)["state"]
    pred = read(f"matched{stream}_",i)
    mean = read("prior",i)["mean"][0]
    P = inv(ordinary[2],0)
    branches = {k:np.stack([ordinary]*2) for k in arms}
    hist,stats,boundaries = [],[],[]
    end = []
    release = []
    coins = signs(i)
    for t,(x,y) in enumerate(inputs(i,stream,(STOPS+late)[-1])):
        ref = Point(ordinary[0],x)
        nxt = step(ordinary,ref.ce(y),t)
        if t<END:
            T = triple(x)
            base = pred["f"][t]
            np.testing.assert_array_equal(ref.force(T),base)
            stats_t = []
            gates_t = []
            for k in arms:
                row = []
                for j,dose in enumerate((1.,-1.)):
                    state = branches[k][j]
                    b = Point(state[0],x)
                    if k=="V":
                        gates_t.append([np.count_nonzero(u!=v) for u,v in zip(ref.masks,b.masks)])
                    g,f = edit(k,b,y,T,ref,P,coins[t],base,mean)
                    v = g-dose*f
                    z = step(state,v,t)
                    dw = z[0]-state[0]
                    row.append([f@f,(P*f)@f,(P*v)@v,(P*g)@f,dw@dw])
                    branches[k][j] = z
                stats_t.append(row)
            stats.append(stats_t)
            boundaries.append(gates_t)
            if t+1 in STOPS:
                np.testing.assert_array_equal(nxt,pred["w"][len(hist)])
                hist.append(np.stack([branches[k] for k in arms]))
        else:
            for k in RELEASE:
                for j in (0,1):
                    state = branches[k][j]
                    b = Point(state[0],x)
                    branches[k][j] = step(state,b.ce(y),t)
            if t+1 in late:
                release.append(np.stack([branches[k] for k in RELEASE]))
                end.append(nxt)
        ordinary = nxt
    write(f"trial{stream}_",i,states=np.stack(hist),stats=np.array(stats),gates=np.array(boundaries),
          release=np.array(release),native=np.array(end),coins=coins)


if __name__=="__main__":
    for i in map(int,sys.argv[2:]):
        trial(i,int(sys.argv[1]))
