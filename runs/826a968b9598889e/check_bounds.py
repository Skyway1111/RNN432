"""Recompute the registered statistics by direct indexing, independent of report.py."""
import re
import sys
from pathlib import Path

import numpy as np

from base import ROOT


def squared(x):
    return np.square(x[...,1:]).reshape(len(x),-1).sum(1)


def check(src, lesson, text):
    n = len(src["index"])
    samples = np.random.default_rng(2031000).integers(n,size=(20000,n))
    records=[]
    def compute(group,op,threshold,a,b=None,c=None,d=None):
        def evaluate(index):
            def r(x,y):
                numerator=np.asarray(x)[index].sum(1)
                return numerator/(index.shape[1] if y is None else np.asarray(y)[index].sum(1))
            value=r(a,b)
            return value if c is None else value-r(c,d)
        point=evaluate(np.arange(n)[None])[0]
        lo,hi=np.percentile(evaluate(samples),[2.5,97.5])
        state="PASS" if (lo>threshold if op==">" else hi<threshold) else "MISS"
        records.append((group,state,op,threshold,point,lo,hi))
    def exact(group,op,threshold,a,b=None):
        def counts(x):
            hit,expected,actual,_=x.reshape(n,-1,4).sum(1).T
            return 2*hit,expected+actual
        first=counts(a)
        compute(group,op,threshold,*first,*(() if b is None else counts(b)))
    def err(group,t,a,b):
        compute(group,"<",t,squared(a),squared(b))
    def contrast(x):
        return x[:,:,1]-x[:,:,0]
    def drift(x):
        return x[:,1]-x[:,0]
    def ordinary(x):
        return np.stack((x[:,0,0],x[:,1,1]),axis=1)
    actual=src["score_L"]
    d=contrast(actual)
    anchor=src["anchor_anchor"][:,1]
    fit=src["pred_L"][:,2:4]
    sec=src["pred_L"][:,8:10]
    h=src["pred_L"][:,0]
    dyn=src["score_dynamic"]
    base=ordinary(actual)
    compute(1,">",.1,src["pred_s"][:,1]-src["pred_s"][:,0])
    compute(1,"<",-.025,d[:,:,1].mean(1))
    compute(1,">",.8,(np.sign(contrast(src["pred_first"])*d[:,:,1]).mean(1)+1)/2)
    compute(1,"<",-.025,contrast(src["score_fixed"])[:,:,1].mean(1))
    err(2,.55,sec[:,0]-base[:,0],h-base[:,0])
    err(2,.80,sec-base,sec[:,::-1]-base)
    err(2,.95,sec-base,fit-base)
    err(2,.85,d-np.diff(sec,axis=1),d)
    err(3,.35,d-contrast(dyn),d)
    err(3,.5,drift(actual)-drift(dyn),drift(actual))
    err(3,.30,ordinary(dyn)-base,fit-base)
    a=src["score_natPairs"]
    b=src["score_dirPairs"]
    compute(4,">",.02,src["score_direct"][:,:,2:5,1].mean((1,2)))
    exact(4,">",.38,a[...,0,:])
    exact(4,">",.06,a[...,0,:],a[...,3,:])
    exact(4,">",.30,b[...,4,:])
    exact(4,">",.08,b[...,4,:],b[...,5,:])
    z=src["score_auxPairs"]
    x=src["sparse_sitePairs"]
    exact(5,">",.78,z[...,1,:])
    exact(5,"<",.32,z[...,0,:])
    exact(5,">",.68,x[...,1,:])
    exact(5,">",.5,x[...,2,:])
    exact(5,">",.52,z[...,5,:])
    exact(5,">",.18,x[...,2,:],x[...,6,:])
    exact(5,">",.08,x[...,2,:],x[...,3,:])
    exact(5,">",.15,z[...,5,:],z[...,6,:])
    err(6,.08,h-anchor[:,2],anchor[:,2])
    compute(6,">",.35,squared(h-anchor[:,0]),squared(anchor[:,0]))
    err(6,.12,h-anchor[:,3],h-anchor[:,0])
    u=src["tangent_proj"][:,:2]-anchor[:,:2]
    err(6,.7,u,h[:,None]-anchor[:,:2])
    err(6,.8,u,src["tangent_proj"][:,1::-1]-anchor[:,:2])
    r=src["account_repl"]-base[:,:,None]
    err(7,.35,r[:,0,6],r[:,0,0])
    err(7,.65,r[:,0,6],r[:,0,4])
    err(7,.60,r[:,1,3],r[:,1,0])
    v=lesson["L"]
    w=v[:,2]-v[:,3]
    compute(8,"<",-.015,w[:,1])
    compute(8,">",.75,(1+np.sign(w[:,1]*lesson["pred"][:,0,1]))/2)
    compute(8,">",2.,squared(v[:,2,:5]-v[:,0,:5]),squared(v[:,3,:5]-v[:,0,:5]))
    parsed=re.findall(r"^P[1-8] .*?\s+(-?\d+\.\d+) \[\s*(-?\d+\.\d+),\s*(-?\d+\.\d+)\] P(\d) (PASS|MISS) ([<>])(-?[\d.]+)$",text,re.M)
    assert len(parsed)==len(records)==35,(len(parsed),len(records))
    peak=0.
    for a,b in zip(parsed,records):
        assert (int(a[3]),a[4],a[5],float(a[6]))==b[:4],(a,b)
        peak=max(peak,np.max(abs(np.array(a[:3],float)-b[4:])))
    assert peak<5.1e-9,peak
    print("independent direct indexing",len(records),"pointwise tests, largest rounding difference",peak)
    for lo,hi in ((1,4),(5,7),(8,8)):
        block=[row for row in records if lo<=row[0]<=hi]
        print("P",lo,"to",hi,sum(row[1]=="PASS" for row in block),"/",len(block))


if __name__=="__main__":
    args=sys.argv[1:] or [ROOT/"result.txt"]
    text="\n".join(Path(v).read_text() for v in args)
    with np.load(ROOT/"evidence.npz") as src,np.load(ROOT/"pulse.npz") as p:
        check(src,p,text)
