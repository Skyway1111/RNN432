"""Reconstruct threshold, assignment and choice measurements from held weights."""
from concurrent.futures import ThreadPoolExecutor
from time import process_time
import sys

import numpy as np
from scipy.special import ndtr, logsumexp

from cohort import OUT, read_frozen, digest, data, write
from model import RNG, matrices
from design import MAIN, SECOND, SHORT, REPL, TAPS

GROUPS={"main":MAIN,"neg":SECOND,"early":SHORT,"repeat":REPL}
COLS=("positive any negative pulse veto largest self Q abs excess missing rms meanR beta a V accuracy loss "
      "H C L lastH lastL same same_wrong good winner_abs winner_rms any_rms failed").split()
IDX={v:i for i,v in enumerate(COLS)}


class Panel:
    def __init__(self,seed):
        x=self.x=RNG(seed).normal(size=(2048,10))
        self.y=x.argsort(axis=1,kind="stable")[:,-2]
        self.rank=np.minimum((x>x[:,9,None]).sum(1),2)
        self.totals=np.bincount(self.rank,minlength=3)
        self.prev=np.zeros_like(x.T)
        self.prev[1:]=np.maximum.accumulate(np.maximum(x[:,:9].T,0),axis=0)
        self.dm=np.maximum(x.T-self.prev,0)
        self.cdf=ndtr(self.prev)
        self.b=np.arange(len(x))

    def measure(self,w,j,base=None):
        # Form thresholds before the final token and every earlier token.
        if not np.isfinite(w).all():
            row=np.zeros(len(COLS))
            row[:7]=-1
            row[-1]=1
            return row,np.full(len(self.x),-1)
        a,r,o=matrices(w.astype(float,copy=False))
        h=np.zeros((len(self.y),16))
        meanraw=np.zeros(16)
        inc=np.zeros(16)
        T=np.empty_like(self.prev)
        drives=np.empty((10,len(h),16))
        for t,x in enumerate(self.x.T):
            z=drives[t]
            if t:
                np.matmul(h,r.T,out=z)
            else:
                z.fill(0)
            T[t]=-z[:,j]/(a[j] if a[j] else 1.)
            if a[j]==0:
                T[t]=np.where(z[:,j]>0,-np.inf,np.inf)
            d=z+self.prev[t,:,None]*a
            meanraw+=np.einsum("ij,ij->j",d,d)
            np.maximum(z+x[:,None]*a,0,out=h)
            d=h-self.dm[t,:,None]*a
            inc+=np.einsum("ij,ij->j",d,d)
        scale=np.where(a!=0,a,1)**2*self.prev.size
        inc/=scale
        meanraw/=scale
        positive=a>0
        winner=int(np.where(positive,inc,np.inf).argmin()) if positive.any() else -1
        both=int(np.where(a!=0,meanraw,np.inf).argmin()) if np.any(a) else -1
        impulse=np.maximum(a,0)
        pulse=np.zeros(16)
        for _ in range(9):
            drive=r@impulse
            pulse+=(drive+a)**2
            impulse=np.maximum(drive,0)
        v=o[:9].mean(0)-o[9]
        def pick(score):
            return int(np.where(positive,score,-np.inf).argmax()) if positive.any() else -1
        gap=ndtr(T)-self.cdf
        signed=gap.mean()
        error=np.abs(gap).mean()
        fresh=error if j==winner else np.abs(ndtr(-drives[:,:,winner]/a[winner])-self.cdf).mean() if winner>=0 else 1.
        logits=h@o.T
        y=logits.argmax(1)
        ok=y==self.y
        loss=(logsumexp(logits,axis=1)-logits[self.b,self.y]).mean()
        rate=np.bincount(self.rank,weights=ok,minlength=3)/self.totals
        last=np.bincount(self.rank,weights=y==9,minlength=3)/self.totals
        if base is None:
            base=y
        row=np.array([winner,both,int(np.where(a<0,meanraw,np.inf).argmin()) if np.any(a<0) else -1,
                      pick(-pulse/scale),pick(a*v),pick(a),pick(-r.diagonal()),
                      signed,error,(error-signed)/2,(error+signed)/2,
                      np.sqrt(inc[j]) if a[j]>0 else -1,r[j].mean(),-r[j,j],a[j],v[j],ok.mean(),loss,
                      *rate,last[0],last[2],(base==y).mean(),((base==y)&~ok).mean(),
                      error<.1 and a[j]>0,fresh,np.sqrt(inc[winner]) if winner>=0 else -1,
                      np.sqrt(meanraw[both]) if both>=0 else -1,0])
        return row,y

    def table(self,weights,j):
        arms,taps,_=weights.shape
        out=np.empty((arms,taps,len(COLS)))
        for t in range(taps):
            ref=None
            for k in range(arms):
                out[k,t],choices=self.measure(weights[k,t],j,ref)
                if k==0:
                    ref=choices
        return out


def score_one(cuts,raw,group,index):
    i=int(raw["ids"][index])
    age=4096 if group=="early" else 8192
    ix=1 if group=="neg" else 0
    j,k=cuts[f"which{age}"][i,[ix,2]]
    s=cuts["s"][i,int(age==8192)]
    sub="E" if ix else str(age)
    locator=index if ix else i
    assess=Panel((2373000,i,age))
    w=raw["w"][index]
    rows=assess.table(w,j)
    rowonly=np.repeat(s[:1].astype(float),4,axis=0)
    rowonly[:,16*(1+j):16*(2+j)]+=cuts["row"+sub][locator]
    direct=assess.table(rowonly[:,None],j)[:,0]
    pred=assess.table(cuts["pred"+sub][locator],j)
    second=Panel((2373100,i,age)).table(w[:3],j)
    out=dict(i=i,j=j,k=k,cut=assess.measure(s[0],j)[0],pred=pred,obs=rows,direct=direct,
             force=cuts["force"+sub][locator],second=second,stats=raw["stats"][index],
             err=raw["err"][index])
    if "release" in raw:
        out["release"]=assess.table(raw["release"][index,:,None],j)[:,0]
    return out


def score(group,audit=False):
    cuts=read_frozen()
    raw=data(group)
    assert raw["w"].shape[1:3]==(len(GROUPS[group]),len(TAPS))
    idx=range(len(raw["ids"]))
    start=process_time()
    def process(index):
        return score_one(cuts,raw,group,index)
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(process,idx))
    result={key:np.stack([r[key] for r in rows]) for key in rows[0]}
    if audit:
        saved=data("score-"+group)
        for k in result:
            np.testing.assert_array_equal(result[k],saved[k])
    else:
        write(OUT/("score-"+group+".npz"),result)
    print(group,"score",digest(result),"cpu",round(process_time()-start,2))


if __name__=="__main__":
    for group in GROUPS if sys.argv[1]=="all" else [sys.argv[1]]:
        score(group,"audit" in sys.argv)
