"""Descriptive checks on paired thresholds, censoring, and the small long sample."""
import numpy as np
from scipy.stats import binomtest

from records import load
from scores import Boot, fmt
from handoff import crossing


def oriented(w):
    u = w[...,:2]
    t = u*(w[...,6:8]-w[...,8:])
    return (u[...,0]*u[...,1]<0) & (t>0).all(-1)


def share(w):
    t = w[...,:2]*(w[...,6:8]-w[...,8:])
    return np.where(oriented(w),t[...,0]/t.sum(-1),.5)


def fraction(w):
    y = share(w)
    return np.where(w[...,0]>0,y,1-y)


def intervals():
    print("Post hoc sensitivity, independent direct products from native weights")
    p,y = load("pairp"),load("pair")
    f = fraction(y["w"][:,:,:,-1])
    a,b,c,d = f.transpose(2,0,1)
    z = (abs(a+b-c-d)-abs(a+c-b-d))/2
    boot = Boot(len(f),2395060)
    boot.show("P9 crossing of mean curve",crossing(z.mean(0,keepdims=True))[0],
              crossing(boot.w@z))
    observed = crossing(z)
    ix = (observed!=1792)&(observed!=9216)
    print("P9 uncensored only",ix.sum(),"crossover MAE full, linear, shared")
    for k in range(3):
        a,b,c,d = p["pred"][:,:,k,:,-1].transpose(2,0,1)
        est = crossing(abs(a+b-c-d)-abs(a+c-b-d))
        print(k,fmt(abs(est[ix]-observed[ix]).mean()))
    y = load("long")
    p = load("longbirth")["w"][:len(y["seed"]),:,-1]
    w = y["w"][:,:,-1]
    keep = oriented(w).all(1)
    leader = (fraction(w[:,0])-.5)*(fraction(p[:,0])-.5)>0
    rev = (fraction(w[:,0])-.5)*(fraction(w[:,3])-.5)<0
    print("P8 descriptive exact binomial intervals for natural leader and swap flip, all arms oriented")
    for x in (leader,rev):
        n = int(keep.sum())
        count = int(x[keep].sum())
        ci = binomtest(count,n).proportion_ci()
        print(count,n,fmt([ci.low,ci.high]))
    a = share(w[keep,1])-share(w[keep,2])
    b = share(p[keep,1])-share(p[keep,2])
    print("P8 aligned conditioned on all arms formed, mean, forecast, r",fmt([a.mean(),b.mean(),np.corrcoef(a,b)[0,1]]))
    w = load("transport")["w"][:,:,:,-1]
    x = fraction(w)
    g = np.diff(np.log(x/(1.-x)),axis=-1)[:,:,0]/.4
    gap = g[:,:5]-g[:,5:]
    print("P10 direct slope response ordinary minus R0",fmt(gap.mean(0)))
    bb = Boot(len(w),2395061)
    bb.report("P10 gap removed relative to native",gap[:,0]-gap[:,1],gap[:,0])


if __name__ == "__main__":
    intervals()
