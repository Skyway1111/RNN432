"""Where does the iid gain come from? Redraw one input and score switches of earlier leaders."""
import sys
from pathlib import Path
import numpy as np
from scipy.special import ndtr
from az.panel import choices
from experiments.teaching import contrasts
from study import HERE,load,cost,digest
from inference import Bands

STATES=("native8192","native10240","native16384","native24576","refit8192","refit10240","refitY10240")
SCORES=("accuracy","pair","redraw","switch","nonpair","lastPair","lastSwitch")

def change(m,s,u,h):
    """Difference in the posterior contrast of the two old leaders."""
    old=u*(1-m)*m**(u-1)-s**u
    new_first=(u-1)*(1-m)*m**(u-2) if u>1 else np.zeros_like(m)
    new=np.where(h>m,m**(u-1),new_first-(h<s)*s**(u-1))
    return new-old

def contribution(weights,x,xp,check=False):
    wins,y=choices(weights,x)
    acc=(wins==y).mean(-1)
    p=ndtr(x)
    q=ndtr(xp)
    if check:
        ref=contrasts(x)
        np.testing.assert_array_equal(y,x.argsort(1)[:,-2])
    pieces=[]
    rows=np.arange(len(x))
    for t in range(2,10):
        b,a=x[:,:t].argsort(1)[:,-2:].T
        m,s=p[rows,a],p[rows,b]
        d=change(m,s,10-t,p[:,t])
        e=change(m,s,10-t,q[:,t])
        r=x.copy()
        r[:,t]=xp[:,t]
        replacement,_=choices(weights,r)
        v=(wins==a).astype(np.int8)-(wins==b)
        w=(replacement==a).astype(np.int8)-(replacement==b)
        raw=d*v/2
        redrawn=(d-e)*(v-w)/4
        actual=np.where(v*w==-1,redrawn,0)
        if check:
            np.testing.assert_allclose(d/2,ref[rows,a,t-2],atol=1e-14)
            np.testing.assert_allclose(-d/2,ref[rows,b,t-2],atol=1e-14)
            np.testing.assert_allclose(e/2,contrasts(r)[rows,a,t-2],atol=1e-14)
            np.testing.assert_allclose(raw,ref[rows,wins,t-2],atol=1e-14)
        pieces.append([v.mean(-1) for v in [raw,redrawn,actual]])
    time=np.stack(pieces,-1)
    pair,redraw,switch=time.sum(-1)
    return np.stack([acc,pair,redraw,switch,acc-.1-pair,time[0,...,-1],time[2,...,-1]],-1),time

def panel(z,i,k,n):
    g=np.random.default_rng(5658000+100*k+i)
    x,xp=g.normal(size=(2,n,10))
    w=z["native"][i]
    weights=np.stack([w[15],w[19],w[31],w[47],z["probe0"][i],z["fork"][i,7],z["fork"][i,8]])
    return contribution(weights,x,xp,i==0 and k==0)

def measure(z,n):
    scores=[]
    paths=[]
    for i in range(len(z["start"])):
        results=[panel(z,i,k,n) for k in range(2)]
        scores.append(np.stack([r[0] for r in results]))
        paths.append(np.stack([r[1] for r in results]))
        if (i+1)%10==0:
            print("starts",i+1,flush=True)
            cost()
    return dict(scores=np.array(scores),paths=np.array(paths),rows=n)

def report(data):
    print("Exploratory after registration, before opening continuation responses. Independent panels.")
    print("PCG64 5658000+i and 5658100+i;",data["rows"],"fresh draws per panel and one redraw of each input 3..10.")
    print("Pair = half posterior-contrast change at the winner, accumulated over 8 potential revisions.")
    print("Redraw = same estimand by a single-input resampling identity. Switch = restricted to max ↔ second moves.")
    print("Nonpair = A minus 0.1 minus pair. Signed changes, not mutually exclusive sets of hits.")
    print("Order E H I. Pointwise paired 95% intervals resample independent trios. Scores:",SCORES)
    d=data["scores"]
    p=d.mean(1)
    b=Bands(len(d))
    np.set_printoptions(precision=6,suppress=True,linewidth=140)
    print("Mean A, pair, redraw, switch, nonpair, last pair, last switch")
    for j,name in enumerate(STATES):
        print(name,p[:,j].mean(0))
    for j,name in enumerate(STATES):
        print("\n"+name)
        for u,v in [(0,1),(0,2),(2,1)]:
            z=p[:,j,u]-p[:,j,v]
            print("EHI"[u]+"-"+"EHI"[v])
            for k,s in enumerate(SCORES):
                q=d[:,:,j,u,k]-d[:,:,j,v,k]
                print(s,b.point(z[:,k]),"repeats",q.mean(0))
            print("pair minus half gain",b.point(z[:,1]-.5*z[:,0]),"switch minus half",b.point(z[:,3]-.5*z[:,0]))
            print("redraw minus pair",b.point(z[:,2]-z[:,1]))
            raw=b.mean(z[:,0])
            if np.quantile(raw[1:],[.025,.975]).prod()>0:
                for k in [1,3]:
                    q=b.mean(z[:,k])/raw
                    print(SCORES[k],"share",q[0],np.quantile(q[1:],[.025,.975]))
            print("by arrival t3..10 pair then switch")
            t=data["paths"][:,:,0, j,u]-data["paths"][:,:,0,j,v]
            s=data["paths"][:,:,2, j,u]-data["paths"][:,:,2,j,v]
            print(t.mean((0,1)),s.mean((0,1)))
    print("digest",digest(d))

if __name__=="__main__":
    path=HERE/"revision.npz"
    if sys.argv[1]=="report":
        report(load(path))
    else:
        z=load(HERE/"data.npz")
        if sys.argv[1]=="check":
            q=panel(z,0,0,1024)
            print("smoke arrays",*[v.shape for v in q])
            cost()
        else:
            a=measure(z,int(sys.argv[1]))
            np.savez(path,**a)
            cost()
