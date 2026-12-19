"""Paired start inference. Only independent starts enter the bootstrap."""
import sys

import numpy as np

from base import DEN, R, ROOT, digest, read
from compete import FEEDBACK
from predict import NAMES, STOPS
from routes import KINDS, METHODS
from run import N
from trial import ARMS

ARCHIVE = ROOT/"evidence.npz"


def collect(i):
    row = {}
    for stage,label in (("score2_",""),("score3_","rep/"),("order","order/"),
                        ("routes","prior/"),("compete","comp/")):
        d = read(stage,i)
        for k,a in d.items():
            if k in ("w","early_w","grad","controls","weights/D","weights/delta"):
                continue
            row[label+k] = a
        if stage=="score2_":
            w = d["weights/D"]
            vs = d["weights/delta"]
            row["weight"] = np.array([
                [np.sum(w*w),np.sum((v-w)**2),(.5+.5*np.sign(v[R]*w[R])).mean()] for v in vs])
    row["stability"] = read("prior",i)["stability"]
    tr = read("trial2_",i)
    row["energy"] = tr["stats"].mean((0,2))
    row["gates"] = tr["gates"].mean((0,1))/1024
    return row


def archive(ids):
    data = [collect(i) for i in ids]
    return {k:np.array([r[k] for r in data]) for k in data[0]}


def safe(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)


class CI:
    def __init__(self,n,dev=False):
        seed = 2119900 if dev else 2115000
        m = 500 if dev else 20000
        sim = np.random.default_rng(seed).integers(n,size=(m,n))
        weights = np.zeros((m+1,n))
        weights[0] = 1.
        np.add.at(weights,(np.arange(1,m+1)[:,None],sim),1.)
        self.weights = weights/n
        self.bounds = []
        print("paired percentile bootstrap",n,m,seed,"start draws",digest({"indices":sim}))

    def avg(self,x):
        return self.weights@np.asarray(x,float)

    def ratio(self,x,y):
        return safe(self.avg(x),self.avg(y))

    def corr(self,x,y):
        a,b = self.avg(x),self.avg(y)
        xy = self.avg(x*y)-a*b
        return safe(xy,np.sqrt(np.maximum(0.,(self.avg(x*x)-a*a)*(self.avg(y*y)-b*b))))

    def line(self,name,sim,cut=None,less=False):
        bad = np.count_nonzero(~np.isfinite(sim))
        lo,hi = np.quantile(sim[1:],[.025,.975])
        suffix = ""
        if cut is not None:
            passed = hi<cut if less else lo>cut
            verdict = "UNDEFINED" if bad else "PASS" if passed else "MISS"
            self.bounds.append((name,verdict))
            suffix = f" {verdict} {'<' if less else '>'}{cut}"
        if bad:
            suffix += f" undefined={bad}"
        print(f"{name} {sim[0]:.8f} [{lo:.8f},{hi:.8f}]"+suffix)
        return sim


def main(a,dev=False):
    n = len(a["Tenergy"])
    c = CI(n,dev)
    L,M,U,C = c.line,c.avg,c.ratio,c.corr
    def response(k,t=128,metric="Z",prefix=""):
        return a[f"{prefix}{t}/{k}/D/{metric}"]
    def count(k):
        return a[k+"/count"]
    def f1(k,j=0):
        z = count(k)
        return U(z[:,0,j],z[:,1,j])
    def recall(k,j=0):
        z = count(k)
        return U(z[:,0,j],2*z[:,3,j])
    def orient(k,j=0):
        z = count(k)
        return U(z[:,2,j],z[:,3,j])
    def mse(k):
        z = a[k+"/error"]
        return U(z[:,0],z[:,1])
    print("T energy exact",DEN,"H stability maximum",a["stability"].max(),
          "capped",np.sum(a["stability"]>36),"other scaled maxima",a["prior/scale"].max(0))
    L("T energy",M(a["Tenergy"]))
    print("P1 signed half-effects of +/- at 128")
    v = response("V")
    mv = M(v)
    L("P1 V Z",mv,.0005)
    L("P1 I/V",safe(M(response("I")),mv),.65)
    L("P1 abs(E)/V",safe(abs(M(response("E"))),mv),.30,True)
    L("P1 R-O",M(response("R")-response("O")),0.)
    L("P1 V-abs(C)",mv-abs(M(response("C"))),0.)
    L("P1 Q/V",safe(M(response("Q")),mv),.60)
    for t in (4,16,64,128,144,256):
        L(f"V Z {t}",M(response("V",t)))
    for h,k in enumerate(ARMS):
        x = response(k)
        print(k,"Z positive",np.sum(x>0),"range",float(x.min()),float(x.max()),
              "change",M(count("128/actual/"+k)[:,4,0])[0],"energy",a["energy"][:,h].mean(0))
        for metric in ("Z","raw","I","acc","choice"):
            L(k+"/"+metric,M(response(k,metric=metric)))
    for s in ("Z","acc","choice"):
        L("sham mean drift/"+s,M(.5*(a["128/C/plus/"+s]+a["128/C/minus/"+s])-a["128/N/"+s]))
    L("R+O+A-V",M(response("R")+response("O")+response("A")-v))
    L("F+H9-R",M(response("F")+response("H9")-response("R")))
    L("R vs O flip reproduction F1",f1("128/actual/R")-f1("128/actual/O"))
    L("V repeat Z",M(response("V",prefix="rep/")))
    print("P2 Exact ordered changes")
    s16 = f1("16/forecast/smooth")
    L("P2 smooth 16",s16,.35)
    L("P2 smooth-scalar 16",s16-f1("16/forecast/scalar"),.10)
    L("P2 clamp gain 16",f1("16/clamped/smooth")-s16,.10)
    L("P2 V changes",M(a["128/changes"][:,0]),.03)
    L("P2 smooth 128",f1("128/forecast/smooth"),.18)
    L("P2 smooth wrong 128",f1("128/forecast/smooth",1),.18)
    L("P2 assignment wrong 128",orient("128/forecast/smooth",1),.65)
    L("P2 smooth-blind 128",f1("128/forecast/smooth")-f1("128/forecast/blind"),.05)
    print("change rate means all wrong fixed harmed")
    for t in STOPS:
        print(t,a[f"{t}/changes"].mean(0),"repeat",a[f"rep/{t}/changes"].mean(0))
    print("flip tables. columns F1 all/wrong, conditional order all/wrong, predicted change, signed logit MSE/zero")
    for name in a:
        if not name.endswith("/count"):
            continue
        k = name[:-6]
        z = count(k)
        summary = [f1(k)[0],f1(k,1)[0],orient(k)[0],orient(k,1)[0],z[:,4,0].mean(),mse(k)[0]]
        print("table",k," ".join(f"{x:.6f}" for x in summary))
    for t in (16,128):
        for prefix in ("","rep/"):
            for k in ("forecast/smooth","forecast/jump","forecast/blind","forecast/prob","forecast/H",
                      "forecast/scalar","clamped/smooth","unseen/blind","unseen/first"):
                key = f"{prefix}{t}/{k}"
                L(key+" F1",f1(key))
                if t==128:
                    L(key+" wrong F1",f1(key,1))
                    L(key+" wrong assignment",orient(key,1))
    k = "128/forecast/smooth"
    for j,label in enumerate(("all","wrong","fix","harm")):
        L("rate "+label,M(a["128/changes"][:,j]))
        L("precision "+label,U(count(k)[:,0,j],2*count(k)[:,4,j]))
        L("recall "+label,recall(k,j))
    for label in ("norm/scalar","ols/scalar","ols/project","norm/blind","clamped/smooth",
                  "midpoint/smooth","forecast/project","unseen/rawFirst","actual/I","actual/E","actual/B","actual/Q"):
        key = "128/"+label
        L(key+" F1",f1(key))
        L(key+" assignment wrong",orient(key,1))
    for j,label in enumerate(NAMES):
        w = a["weight"][:,j]
        L(label+" weight error/zero",U(w[:,1],w[:,0]))
        L(label+" R sign",M(w[:,2]))
    print("P3 teacher order and persistence")
    L("P3 lost through local deletion",1-recall("order/local/drop"),.15,True)
    L("P3 Z remaining",U(response("V",256),v),.20)
    L("P3 exact flip remaining",recall("256/keep/V"),.50,True)
    for t in (144,256):
        for label in ("V","C"):
            L(f"{label} Z {t}",M(response(label,t)))
            L(f"{label} changed {t}",M(a[f"{t}/{label}/changed"][:,0]))
            L(f"{label} retained {t}",recall(f"{t}/keep/{label}"))
    for label in ("global/one","global/pair","global/cap","global/smooth","local/drop","local/new",
                  "local/relay","local/forecast","local/P7","local/gate7","local/smooth7","local/cap7",
                  "local/P7raw","local/gate7raw"):
        key = "order/"+label
        L(key+" F1",f1(key))
        L(key+" wrong F1",f1(key,1))
    L("forecast new (wrong) vs cap",f1("order/local/smooth7",1)-f1("order/local/cap7",1))
    for k in ("power","gate","predict"):
        u = a["order/mixed/"+k]
        L("local "+k+" power",U(u[:,1],u[:,0]))
        L("local "+k+" signed projection",U(u[:,2],u[:,0]))
    print("max cube residual by basis",a["order/basis/check"].max(0))
    for k in ("one","pair","cap","smooth","V"):
        L("global signed "+k,M(a["order/global/"+k+"/align"]))
    rare = a["rare"]
    for j,label in enumerate(("rows","T power","logit power","raw signed (can cancel)","all","wrong","fix","harm")):
        L("top 1% share "+label,U(rare[:,1,j],rare[:,0,j]))
    overlap = a["order/local/overlap"]
    print("cube rows, four actual flip counts, lost, restored",overlap.sum(0))
    for j,label in enumerate(("all","wrong")):
        L("restored by signed forecast "+label,U(overlap[:,0,9+j],overlap[:,0,5+j]))
        L("conflict fraction of flips "+label,U(overlap[:,1,1+j],overlap[:,0,1+j]))
        L("conflict fraction of lost "+label,U(overlap[:,1,5+j],overlap[:,0,5+j]))
    L("conflict prevalence",U(overlap[:,1,0],overlap[:,0,0]))
    secondary(a,c,v,f1,orient)
    print("registered bounds",len(c.bounds))
    for label in ("PASS","MISS","UNDEFINED"):
        ks = [k for k,t in c.bounds if t==label]
        print(label,len(ks)," | ".join(ks))


def secondary(a,c,v,f1,orient):
    L,M,U,C = c.line,c.avg,c.ratio,c.corr
    print("P4 common recurrent weights through different uses")
    def pooled(x):
        r,s,g = (M(x[:,i]) for i in range(3))
        return safe(g,np.sqrt(r*s))
    for j,kind in enumerate(KINDS):
        actual = a[f"comp/128/{kind}/actual"][:,3]
        L("P4 "+kind+" cosine",M(actual),-.40,True)
        start = a["prior/raw"][:,-1,j,3]
        blind = a["prior/H"][:,-1,j,3]
        for t in STOPS:
            z = a[f"comp/{t}/{kind}/actual"]
            L(f"{kind} cosine {t}",M(z[:,3]))
            L(f"{kind} pooled {t}",pooled(z))
            L(f"{kind} logit pooled {t}",pooled(a[f"comp/{t}/{kind}/logits"]))
        for key in METHODS:
            other = a["prior/"+key][:,-1,j,3]
            L(kind+" "+key+" cosine",M(other))
            L(kind+" "+key+" RMSE",np.sqrt(M((other-actual)**2)))
            L(kind+" "+key+" corr",C(actual,other))
        L("P4 "+kind+" H/initial cosine MSE",U((blind-actual)**2,(start-actual)**2),.35,True)
        L(kind+" H/mean MSE",U((blind-actual)**2,(actual-actual.mean())**2))
        L(kind+" H/uniform MSE",U((blind-actual)**2,(a["prior/uniform"][:,-1,j,3]-actual)**2))
        L(kind+" H/ridge MSE",U((blind-actual)**2,(a["prior/ridge"][:,-1,j,3]-actual)**2))
        print(kind,"negative cosines by prediction, outcome",np.sum(blind<0),np.sum(actual<0),
              "absolute error quantiles",np.quantile(abs(blind-actual),[0,.25,.5,.75,.95,1.]))
        L(kind+" gauge share of d squared",U(a[f"comp/128/{kind}/gauge"][:,:2].sum(1),
                                           a[f"comp/128/{kind}/actual"][:,:2].sum(1)))
    cv = a["comp/128/V/actual"][:,3]
    L("P4 cosine gain over 4",M(cv-a["comp/4/V/actual"][:,3]),-.20,True)
    print("frequency bands V, T. energies and cross in four bands",a["prior/bands"].mean(0))
    cert = a["prior/cert"]
    print("finite grid bound nonvacuous",np.sum(cert[:,:,4]<cert[:,:,1],axis=0),
          "weak counts",cert[:,:,0].mean(0))
    print("P5 crossed feedback and opposite credit")
    h = a["comp/128/feedback/H"][:,3]
    for j,case in enumerate(FEEDBACK):
        y = a["comp/128/feedback/"+case][:,3]
        L(case+" feedback",M(y))
        L(case+" feedback MSE/zero",U(a["comp/128/V/feedbackErr"][:,j],a["comp/128/V/norm"]))
        if case!="H":
            L("P5 "+case+" minus H",M(y-h),.25)
    L("P5 H cosine MAE",M(abs(h-cv)),.10,True)
    L("P5 opposite/R weight power",U(a["comp/Jn/length"],a["comp/R/length"]),1.75)
    L("P5 opposite-R changes",M(a["128/actual/Jn/count"][:,4,0]-a["128/actual/R/count"][:,4,0]),.01)
    for k in ("R","J","Jn"):
        L(k+" change rate",M(a["128/actual/"+k+"/count"][:,4,0]))
        L(k+" matched forecast F1",f1("comp/matched/"+k))
    L("P5 opposite wrong F1",f1("comp/matched/J",1),.30)
    L("P5 opposite-same wrong F1",f1("comp/matched/J",1)-f1("comp/matched/swapJ",1),.10)
    print("P6 age, susceptibility and order controls")
    early = a["comp/128/early"][:,3]
    L("early cosine",M(early))
    L("P6 later-earlier cosine",M(cv-early),-.10,True)
    L("P6 early H/initial MSE",U((early-a["prior/early_H"][:,-1,0,3])**2,
                                  (early-a["prior/early_raw"][:,-1,0,3])**2),1.,True)
    z = a["prior/blind_Z"][:,-1]
    L("P6 H response corr",C(z,v),.50)
    L("P6 corr gain over tangent",C(z,v)-C(a["prior/local_Z"],v),.10)
    for k in ("prior/prior_Z","prior/local_Z","start/acc","start/Z","start/choice"):
        L("response corr "+k,C(a[k],v))
    L("blind Z",M(z))
    L("blind Z MSE/zero",U((z-v)**2,v*v))
    L("blind slope vs baseline Z corr gain",C(z,v)-C(a["prior/prior_Z"],v))
    L("P6 B/V",U(a["128/B/D/Z"],v),.75)
    L("P6 smooth-cap wrong F1",f1("order/global/smooth",1)-f1("order/global/cap",1),.03)
    L("P6 smooth-CE wrong F1",f1("128/forecast/smooth",1)-f1("128/forecast/scalar",1),.05)
    L("P6 blind wrong assignment",orient("128/unseen/blind",1),.55)


if __name__=="__main__":
    mode = sys.argv[1]
    if mode=="dev":
        data = archive([-13])
        main(data,True)
    elif mode in ("collect","recount","audit"):
        data = archive([0] if mode=="audit" else range(N))
        print("evidence",len(data),digest(data))
        if mode=="collect" and not ARCHIVE.exists():
            np.savez_compressed(ARCHIVE,**data)
        with np.load(ARCHIVE) as saved:
            assert set(saved.files)==set(data)
            for k,x in data.items():
                np.testing.assert_array_equal(x,saved[k][:len(x)])
        if mode!="audit":
            main(data)
    elif mode=="report":
        with np.load(ARCHIVE) as f:
            main(dict(f))
    else:
        raise ValueError(mode)
