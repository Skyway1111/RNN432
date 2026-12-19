"""Post hoc decomposition of existing gap predictions. No changed solver or forecast."""
import sys
from time import process_time

import numpy as np
from scipy.special import ndtr,ndtri

from common import ROOT,CAPS,STREAM,read,weights,write,sha,dev
from direct import classify
from forecast import rays
from high import forecast
from scores import Panel,mean,ratio

GROUPS=((1,7),(1,3),(4,3),(6,3),(8,3),(12,3))
N=16
PART=("safe M<last","safe M last","accepted then loses","recovered late","chord","budget","gap - plain","outer")


def acceptance(w,orient,b):
    f,s,p,q,_=rays(int(CAPS[b]))
    n=len(q)
    flat=w.flat()
    a=np.repeat(f[:,:10],2,axis=0)
    row=np.arange(n)
    start=orient[3].astype(int)
    safe=start==2
    threshold=np.ones(n)
    won=safe.copy()
    knot=np.zeros(n,dtype=int)
    # Replay each knot with dense direct inference. No marginal extrapolation.
    for j in range(3):
        x=a.copy()
        x[row,p]=f[:,15+j].repeat(2)
        x[row,q]=f[:,18+j].repeat(2)
        raw=np.ascontiguousarray(np.pad(x.T,((0,0),(0,-n%8))))
        y,t,_,_=classify(flat,raw)
        np.testing.assert_array_equal(t[:n],q)
        active=~won
        if j==0:
            active&=start==0
        knot[active]=j+1
        won|=active&(y[:n]==q)
        threshold[active]=s[f[:,13].astype(int).repeat(2)[active],5+j]
    assert np.all(orient[2,won]+1e-10>=threshold[won])
    assert np.all(orient[2,~won]<=1-threshold[~won]+1e-10)
    return won,threshold,knot,a,p,q


def suffix(w,orient,g,b,i,test=False):
    won,threshold,_,a,p,q=acceptance(w,orient,b)
    n=len(q)
    row=np.arange(n)
    flat=w.flat()
    safe=orient[3]==2
    tails=np.stack([ndtr(-a[row,p]),ndtr(-a[row,q])],1)
    splits=[]
    for h in range(2):
        rng=STREAM([2258010 if test else 2248010,g,b,i,h])
        hits=np.zeros(n)
        early=np.zeros(n)
        late=np.zeros(n)
        for l in range(0,n,2048):
            key=slice(l,l+2048)
            x=np.repeat(a[key],N,axis=0)
            v=(rng.random((len(x)//N,N))+np.arange(N))/N
            for j,slot in enumerate((p,q)):
                x[np.arange(len(x)),slot[key].repeat(N)]=-ndtri(
                    tails[key,j,None]*v**((2-j)/3)).ravel()
            y,t,_,_=classify(flat,np.ascontiguousarray(x.T))
            np.testing.assert_array_equal(t,q[key].repeat(N))
            correct=(y==t).reshape(-1,N)
            after=v<threshold[key,None]
            hits[key]=correct.mean(1)
            early[key]=((~correct)&after).mean(1)*won[key]
            late[key]=-(correct&after).mean(1)*(~won[key])
        gap,plain,free=orient[:3]
        chord=free-hits-early-late
        d=np.array([(early*safe*(p<9)).mean(),(early*safe*(p==9)).mean(),
                    (early*~safe).mean(),late.mean(),chord.mean(),(plain-free).mean(),
                    (gap-plain).mean(),hits.mean()])
        np.testing.assert_allclose(d.sum(),gap.mean(),atol=1e-12)
        splits.append(d)
    return np.stack(splits)


def run(test):
    if test:
        w=dev()
        orient,_=forecast(w)
        print("Development decomposition",suffix(w,orient,1,7,0,True))
        return
    frozen=read(ROOT/"high.npz")
    results=[]
    for g,b in GROUPS:
        pred=read(ROOT/f"pred{g:02}.npz")
        values=[]
        for i in range(192):
            w=weights(g,i)
            if b==7:
                orient,_=forecast(w)
                assert sha(orient)==frozen["hashes"][i]
            else:
                orient=pred["orient"][i]
            np.testing.assert_allclose(orient[:2].mean(1),pred["table"][i,b,2:4,0],atol=1e-11)
            values.append(suffix(w,orient,g,b,i))
        results.append(np.stack(values))
        print("diagnostic",g,b,process_time(),flush=True)
    write(ROOT/"attribution.npz",values=np.stack(results))


def score():
    print("\nExploratory signed attribution",PART)
    allparts=read(ROOT/"attribution.npz")["values"]
    for (g,b),raw in zip(GROUPS,allparts):
        panel=Panel(g)
        parts=raw.mean(1)
        parts[:,-1]-=panel.r
        print("group",g,"cap",CAPS[b],"mean contributions",parts.mean(0))
        for m in ("plain","gap"):
            a=parts.copy()
            if m=="plain":
                a[:,6]=0.
            e=panel.kept(b,m)-panel.r
            np.testing.assert_allclose(a.sum(1),e,atol=1e-11)
            c=a*e[:,None]
            c[:,-1]-=panel.se**2
            shares=c.mean(0)/panel.dense[:,b].mean()
            np.testing.assert_allclose(shares.sum(),panel.errors(b,m).mean()/panel.dense[:,b].mean(),atol=1e-11)
            print(m,"signed risk / iid",shares,"total",shares.sum())
            if (g,b)==(1,7):
                print("cluster intervals",*(ratio(v,panel.dense[:,b]) for v in c.T))
                print("checked minus both safe",ratio(c[:,2]-c[:,:2].sum(1),panel.dense[:,b]))
                for i in (120,132):
                    print("seed",2160000+i,"accuracy",panel.r[i],"error",e[i],"parts",a[i])
        print("safe winner missed mass",mean(parts[:,:2].sum(1)),
              "rescues after lost endpoint",mean(-parts[:,3]))


if __name__=="__main__":
    if sys.argv[1]=="score":
        score()
    else:
        run(sys.argv[1]=="dev")
