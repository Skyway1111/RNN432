"""Additional signed and repeatability tests, separate from the main registrations."""
import sys
import numpy as np
import start
from base import ROOT, digest, read, stamp
from balance import balanced,forecast
from repeat import repeated
from run import N

FILE = ROOT/"extra.npz"


def data(i):
    a = {f"b/{k}":v for k,v in read("balanced",i).items() if k!="end"}
    a.update({f"r/{k}":v for k,v in read("repeat",i).items() if not k.endswith("/w")})
    return a


def archive(ids):
    rows = [data(i) for i in ids]
    return {k:np.array([v[k] for v in rows]) for k in rows[0]}


def report(a,dev=False):
    from report import CI
    c = CI(len(a["b/check"]),dev)
    L,M,U = c.line,c.avg,c.ratio
    def f1(label,k=0):
        v = a[label+"/count"]
        return U(v[:,0,k],v[:,1,k])
    print("P7 equalized increments in squared force and step")
    print("max relative energy errors",np.max(a["b/check"],0))
    print("mean gradient and step terms",np.mean(a["b/energy"],0))
    L("P7 opp/sum power",U(a["b/opp/length"],a["b/sum/length"]),1.75)
    L("P7 opp-sum changes",M(a["b/opp/rate"][:,0]-a["b/sum/rate"][:,0]),.01)
    L("P7 opp F1",f1("b/opp/same"),.30)
    L("P7 opp-swap F1",f1("b/opp/same")-f1("b/opp/swap"),.10)
    for label in ("sum","opp"):
        L("P7 "+label+" change",M(a["b/"+label+"/rate"][:,0]))
        L("P7 "+label+" F1",f1("b/"+label+"/same"))
        L("P7 "+label+" wrong F1",f1("b/"+label+"/same",1))
    print("P8 reproducibility ratio and persistence")
    for t in (4,16,64,128):
        for tag in ("V","M","C"):
            k = f"r/{t}/{tag}"
            x,y = (a[k+"/"+s+"/D/Z"] for s in ("A","B"))
            power = a[k+"/repower"]
            zq = U(x*y,.5*(x*x+y*y))
            dq = U(power[:,0],power[:,1])
            tag0 = f"{t}/{tag}"
            primary = t==128 and tag=="V"
            L(tag0+" Z",zq,.60 if primary else None)
            L(tag0+" logit",dq)
            L(tag0+" Z-logit",zq-dq,.20 if primary else None)
            L(tag0+" repeat F1",f1(k+"/replay"),.25 if primary else None,True)
            L(tag0+" repeat wrong F1",f1(k+"/replay",1))
            L(tag0+" otherAtN F1",f1(k+"/otherAtN"))
            L(tag0+" otherAtMid F1",f1(k+"/otherAtMid"))
    initial = a["r/128/V/A/D/Z"]
    final = a["r/640/V/A/D/Z"]
    L("P8 late Z",M(final),0.)
    L("P8 late fraction",U(final,initial),.50,True)
    for t in (128,256,384,640):
        for tag in ("V","C"):
            k = f"r/{t}/{tag}"
            for s in ("Z","acc","choice"):
                L(k+" D "+s,M(a[k+"/A/D/"+s]))
            if t==128:
                continue
            z = a[k+"/retain/count"]
            L(k+" changes",M(z[:,4,0]))
            L(k+" retention",U(z[:,0,0],2*z[:,3,0]))
            L(k+" wrong retention",U(z[:,0,1],2*z[:,3,1]))
    for label in ("PASS","MISS","UNDEFINED"):
        ks = [k for k,t in c.bounds if t==label]
        print(label,len(ks)," | ".join(ks))


if __name__=="__main__":
    stage = sys.argv[1]
    if stage=="lock":
        for k in sys.argv[2:]:
            stamp(k,N)
    elif stage in ("forecast","test","dev"):
        for i in map(int,sys.argv[2:]):
            if stage in ("forecast","dev"):
                forecast(i)
            if stage in ("test","dev"):
                balanced(i)
                repeated(i,True)
            if stage=="dev":
                report(archive([i]),True)
    elif stage in ("collect","recount","audit"):
        rows = archive([0] if stage=="audit" else range(N))
        print("extra",len(rows),digest(rows))
        if stage=="collect" and not FILE.exists():
            np.savez_compressed(FILE,**rows)
        with np.load(FILE) as f:
            assert set(f.files)==set(rows)
            for k,v in rows.items():
                np.testing.assert_array_equal(f[k][:len(v)],v)
        if stage!="audit":
            report(rows)
