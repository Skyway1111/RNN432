"""Prospective support feedback estimate from the two conditional slope changes."""
import sys

import numpy as np

from model import RNG, matrices, CACHE
from pressure import contrast, row_inputs, ndtr
from cohort import read_frozen, write, OUT, digest, data


def sensitivity(s,j,x):
    w,m,v=s.astype(float)
    a0=matrices(w)[0][j]
    z,t,q,h,coeff,_=row_inputs(w,x,j)
    hi=x[:,:9].argsort(1)[:,[-2,-1]]
    o=matrices(w)[2]
    b,a=(o[hi,j]-o[9,j]).T
    u=ndtr(-t)
    density=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    mid=(u<q)&(u>h)
    c=q-h
    du=density*(h*mid-c*(u<h))/q
    dd=density*(c*(u>q)-(1-q)*mid)/(1-h)
    g=coeff@z/len(x)
    scale=1/(np.sqrt(matrices(v)[1][j]/(1-.999**8193))+1e-8)
    # Unit-time derivatives of T and g under the direct update -P g.
    slope=(g*scale)@z.T/a0
    D=np.stack([a*du,-b*dd])*np.sign(a0)
    velocity=(slope*D)@z/len(x)
    norm=np.linalg.norm(g,axis=-1)
    rate=(g*velocity).sum(1)/np.maximum(norm**2,1e-24)
    def predicted(tau):
        moved=ndtr(-t-tau*slope)
        new=contrast(q,h,moved,np.sign(a0),a,b)
        return np.stack([new[0][0],new[1][1]])@z/len(x)
    eps=1e-8
    fd=(predicted(eps)-predicted(-eps))/(2*eps)
    jac=np.linalg.norm(fd-velocity,axis=-1)/np.maximum(1,np.linalg.norm(velocity,axis=-1))
    tau=.005*8
    cf=np.linalg.norm(predicted(tau),axis=-1)
    sym=(cf-norm)/np.maximum(cf+norm,1e-15)
    baseline=np.array([mid.mean()-(u<h).mean(),mid.mean()-(u>q).mean()])
    raw=(D*(g@z.T/a0))@z/len(x)
    rawrate=(g*raw).sum(1)/np.maximum(norm**2,1e-24)
    veto=np.full(2,o[:9,j].mean()-o[9,j])
    strength=np.full(2,abs(a0))
    return np.stack([norm,rate,sym,baseline,jac,rawrate,veto,strength])


def pilot():
    from scipy.stats import spearmanr
    rows=[]
    for i in range(20):
        x=RNG(2361500+i).normal(size=(2048,10))
        for p in sorted(CACHE.glob(f"dev2{i}_*.npz")):
            f=np.load(p)
            j=int(f["j"])
            z=sensitivity(f["s"],j,x)
            r=f["r"][[1,2,9,10],1:3,7]
            observed=(r[:2]-r[2:])/np.maximum(r[:2]+r[2:],1e-14)
            rows.append([f["s"][0,j],z,observed])
    sign=np.array([r[0] for r in rows])
    z=np.stack([r[1] for r in rows])
    y=np.stack([r[2] for r in rows])
    print("fd error",z[:,4].max())
    for g in (sign>0,sign<0):
        for t in (0,1):
            for k in (0,1):
                x=z[g,:4,k]
                u=y[g,k,t]
                print(sum(g),t,k,"obs mean, sign+, predicted sign, rho vs norm,rate,sym,base",
                      round(u.mean(),4),round((u>0).mean(),4),np.mean(x[:,1:]*u[:,None]>0,axis=0).round(3),
                      np.array([spearmanr(col,u).statistic for col in x.T]).round(3))
    print(np.column_stack([sign,z[:,0],z[:,1],z[:,2],y[:,:,0],y[:,:,1]]).round(4))


def generate(check=False):
    cuts=read_frozen()
    forecasts={}
    for group,ids,slot in [("main",range(64,len(cuts["s"])),0),("neg",cuts["neg"][cuts["neg"]>=64],1)]:
        rows=[]
        for i in ids:
            x=RNG((2372500,int(i))).normal(size=(2048,10))
            rows.append(sensitivity(cuts["s"][i,1],cuts["which8192"][i,slot],x))
        forecasts[group]=np.stack(rows)
        forecasts[group+"ids"]=np.array(ids)
    if check:
        assert digest(forecasts)==digest(data("feedback"))
    else:
        write(OUT/"feedback.npz",forecasts)
    print("Feedback forecast",digest(forecasts))


def report():
    from score import GROUPS
    forecasts=data("feedback")
    print("Scalar amplification. Forecast",digest(forecasts))
    for ig,k in enumerate(["main","neg"]):
        raw=data("score-"+k)
        pick=raw["i"]>=64
        np.testing.assert_array_equal(raw["i"][pick],forecasts[k+"ids"])
        z=forecasts[k]
        r=raw["stats"][pick]
        n=len(z)
        print(k,n,"finite-difference rel error max, median, fraction above .001",
              z[:,4].max(),np.median(z[:,4]),(z[:,4]>.001).mean())
        w=RNG(2378010+ig).multinomial(n,[1/n]*n,size=20000).astype(float)/n
        norm=1-np.einsum("ij,ij->i",w,w)
        def concordance(x,y):
            s=np.sign((x[:,None]-x)*(y[:,None]-y))
            return .5+.5*np.r_[s.sum()/(n*(n-1)),np.einsum("ij,ij->i",w@s,w)/norm]
        def show(label,vals,threshold=None):
            lo,hi=np.quantile(vals[1:],[.025,.975])
            marker="" if threshold is None else ("PASS" if lo>threshold else "MISS")+f" > {threshold}"
            print(f"{label:27} {vals[0]: .6f} [{lo: .6f}, {hi: .6f}] {marker}".rstrip())
        for l in (0,1):
            a,b=[GROUPS[k].index(mode+l) for mode in [1,9]]
            for t in (1,2):
                x,y=r[:,a,t,7],r[:,b,t,7]
                target=(x-y)/np.maximum(x+y,1e-14)
                print("UD"[l],["","2..16","17..64"][t],"mean asymmetry",target.mean())
                pos=k=="main" and l==1
                scores=concordance(z[:,1,l],target)
                show("P7 log-norm derivative",scores,(.68 if t==1 else .62) if pos else None)
                for idx,name in [(0,"initial norm"),(5,"no Adam"),(3,"occupancy"),(2,"finite shift"),(6,"veto"),(7,"absolute input")]:
                    baseline=concordance(z[:,idx,l],target)
                    show(name,baseline)
                    show("P7 advantage vs "+name,scores-baseline,.03 if pos and t==1 and idx==0 else None)
                hits=(1+np.sign(z[:,1,l])*np.sign(target))/2
                show("sign hit",np.r_[hits.mean(),w@hits])


if __name__=="__main__":
    {"pilot":pilot,"predict":generate,"audit":lambda:generate(True),"report":report}[sys.argv[1]]()
