"""Independent direct resampling of every registered bound and an influence check."""
import re
import sys
from pathlib import Path

import numpy as np
from base import ROOT, WORK


def rules(a,b):
    n = len(a["Tenergy"])
    rng = np.random.default_rng(2115000)
    draws = rng.integers(n,size=(20000,n))
    def M(x):
        # First observation, leave-one-start-out, resampled means.
        return np.r_[x.mean(),(x.sum()-x)/(n-1),x[draws].mean(axis=1)]
    def ratio(x,y):
        return M(x)/M(y)
    def rho(x,y):
        r,s = M(x),M(y)
        return (M(x*y)-r*s)/np.sqrt((M(x*x)-r*r)*(M(y*y)-s*s))
    def Z(key):
        return a["128/"+key+"/D/Z"]
    def F(x,j=0):
        return ratio(x[:,0,j],x[:,1,j])
    def forecast(k,j=0,t=128):
        return F(a[f"{t}/forecast/{k}/count"],j)
    v = Z("V")
    dz = M(v)
    yield "P1 V Z",dz,.0005
    yield "P1 I/V",M(Z("I"))/dz,.65
    yield "P1 abs(E)/V",abs(M(Z("E")))/dz,.30
    yield "P1 R-O",M(Z("R")-Z("O")),0.
    yield "P1 V-abs(C)",dz-abs(M(Z("C"))),0.
    yield "P1 Q/V",M(Z("Q"))/dz,.60
    x = forecast("smooth",t=16)
    yield "P2 smooth 16",x,.35
    yield "P2 smooth-scalar 16",x-forecast("scalar",t=16),.1
    yield "P2 clamp gain 16",F(a["16/clamped/smooth/count"])-x,.1
    s = a["128/forecast/smooth/count"]
    yield "P2 V changes",M(s[:,3,0]),.03
    yield "P2 smooth 128",F(s),.18
    yield "P2 smooth wrong 128",F(s,1),.18
    yield "P2 assignment wrong 128",ratio(s[:,2,1],s[:,3,1]),.65
    yield "P2 smooth-blind 128",F(s)-forecast("blind"),.05
    overlap = a["order/local/overlap"]
    yield "P3 lost through local deletion",ratio(overlap[:,0,5],overlap[:,0,1]),.15
    yield "P3 Z remaining",ratio(a["256/V/D/Z"],v),.20
    r = a["256/keep/V/count"]
    yield "P3 exact flip remaining",ratio(.5*r[:,0,0],r[:,3,0]),.50

    def cos(x):
        return x[...,2]/np.sqrt(x[...,0]*x[...,1])
    for j,k in enumerate(("V","T")):
        y = cos(a[f"comp/128/{k}/actual"])
        yield "P4 "+k+" cosine",M(y),-.40
        h = cos(a["prior/H"][:,-1,j])
        init = cos(a["prior/raw"][:,-1,j])
        yield "P4 "+k+" H/initial cosine MSE",ratio((y-h)**2,(y-init)**2),.35
    actual = cos(a["comp/128/V/actual"])
    yield "P4 cosine gain over 4",M(actual-cos(a["comp/4/V/actual"])), -.20
    h = cos(a["comp/128/feedback/H"])
    for k in ("zero","diag","sign"):
        yield "P5 "+k+" minus H",M(cos(a["comp/128/feedback/"+k])-h),.25
    yield "P5 H cosine MAE",M(abs(h-actual)),.10
    yield "P5 opposite/R weight power",ratio(a["comp/Jn/length"],a["comp/R/length"]),1.75
    yield "P5 opposite-R changes",M(a["128/actual/Jn/count"][:,4,0]-a["128/actual/R/count"][:,4,0]),.01
    o = F(a["comp/matched/J/count"],1)
    yield "P5 opposite wrong F1",o,.30
    yield "P5 opposite-same wrong F1",o-F(a["comp/matched/swapJ/count"],1),.10
    early = cos(a["comp/128/early"])
    yield "P6 later-earlier cosine",M(actual-early),-.10
    eh,ei = [cos(a["prior/early_"+k][:,-1,0]) for k in ("H","raw")]
    yield "P6 early H/initial MSE",ratio((eh-early)**2,(ei-early)**2),1.
    corr = rho(a["prior/blind_Z"][:,-1],v)
    yield "P6 H response corr",corr,.50
    yield "P6 corr gain over tangent",corr-rho(a["prior/local_Z"],v),.10
    yield "P6 B/V",ratio(Z("B"),v),.75
    yield "P6 smooth-cap wrong F1",F(a["order/global/smooth/count"],1)-F(a["order/global/cap/count"],1),.03
    yield "P6 smooth-CE wrong F1",F(s,1)-forecast("scalar",1),.05
    b1 = a["128/unseen/blind/count"]
    yield "P6 blind wrong assignment",ratio(b1[:,2,1],b1[:,3,1]),.55
    yield "P7 opp/sum power",ratio(b["b/opp/length"],b["b/sum/length"]),1.75
    yield "P7 opp-sum changes",M(b["b/opp/rate"][:,0]-b["b/sum/rate"][:,0]),.01
    z = F(b["b/opp/same/count"])
    yield "P7 opp F1",z,.30
    yield "P7 opp-swap F1",z-F(b["b/opp/swap/count"]),.10
    u,w = b["r/128/V/A/D/Z"],b["r/128/V/B/D/Z"]
    power = b["r/128/V/repower"]
    value = ratio(2*u*w,u*u+w*w)
    yield "128/V Z",value,.60
    yield "128/V Z-logit",value-ratio(power[:,0],power[:,1]),.20
    yield "128/V repeat F1",F(b["r/128/V/replay/count"]),.25
    yield "P8 late Z",M(b["r/640/V/A/D/Z"]),0.
    yield "P8 late fraction",ratio(b["r/640/V/A/D/Z"],u),.50


def verify(files):
    lines = {}
    for file in files:
        for line in Path(file).read_text().splitlines():
            match = re.fullmatch(r"(.*?) ([^ ]+) \[([^,]+),([^\]]+)\] (PASS|MISS) ([<>])([^ ]+)",line)
            if match:
                label,mid,lo,hi,answer,op,threshold = match.groups()
                lines[label] = np.array([mid,lo,hi],float),answer,op,float(threshold)
    assert len(lines)==47,len(lines)
    with np.load(ROOT/"evidence.npz") as z,np.load(ROOT/"extra.npz") as q:
        a,b = dict(z),dict(q)
    stats = list(rules(a,b))
    assert len(stats)==47
    n = len(a["Tenergy"])
    samples = np.stack([z[n+1:] for k,z,t in stats])
    point = np.array([z[0] for k,z,t in stats])
    se = samples.std(1,ddof=1)
    scale = np.quantile(np.max(abs((samples-point[:,None])/se[:,None]),axis=0),.95)
    print("Direct bootstrap 47 bounds. Exploratory two-sided simultaneous max standard error multiplier",scale)
    passed = 0
    maxerr = 0.
    for j,(k,z,t) in enumerate(stats):
        reported,verdict,op,threshold = lines[k]
        assert threshold==t
        lo,hi = np.quantile(samples[j],[.025,.975])
        maxerr = max(maxerr,max(abs(reported-[z[0],lo,hi])))
        ok = hi<t if op=="<" else lo>t
        assert ok==(verdict=="PASS")
        joint = (z[0]+scale*se[j]<t) if op=="<" else (z[0]-scale*se[j]>t)
        passed += joint
        print(k,verdict,"drop-one point range",f"{z[1:n+1].min():.7f} {z[1:n+1].max():.7f}","simultaneous",int(joint))
    assert maxerr<5.1e-9
    print("direct estimates, percentile bounds and verdicts all matched, max rounding error",maxerr)
    print("simultaneous sensitivity",passed,"of",len(stats))


def terminal_check(file):
    draws = np.random.default_rng(2115000).integers(48,size=(20000,48))
    def samples(x):
        return np.r_[x.mean(),x[draws].mean(1)]
    lines = Path(file).read_text().splitlines()
    def check(k,z,t,less=False):
        rows = [v for v in lines if v.startswith(k+" ")]
        assert len(rows)==1
        match = re.fullmatch(r"([^ ]+) \[([^,]+),([^\]]+)\] (PASS|MISS) ([<>])([^ ]+)",rows[0][len(k)+1:])
        mid,lo,hi,result,op,threshold = match.groups()
        bounds = np.quantile(z[1:],[.025,.975])
        assert np.max(abs(np.r_[z[0],bounds]-np.array([mid,lo,hi],float)))<5.1e-9
        meets = bounds[1]<t if less else bounds[0]>t
        assert float(threshold)==t and op==("<" if less else ">") and meets==(result=="PASS")
        print("verified",k,result)
    with np.load(ROOT/"terminal.npz") as f:
        for prefix in ("3/","10/"):
            v,b,w = [samples(f[prefix+k+"/D"][:,0]) for k in "VBW"]
            check(prefix+"D Z V",v,0.)
            check(prefix+"abs B / V",abs(b)/v,.4,True)
            check(prefix+"W/V",w/v,.6)
            check(prefix+"B changes",samples(f[prefix+"B/count"][:,4,0]),.002)
    print("terminal estimates, percentile bounds and verdicts all matched")


if __name__=="__main__":
    verify(sys.argv[1:3])
    if len(sys.argv)>3:
        terminal_check(sys.argv[3])
