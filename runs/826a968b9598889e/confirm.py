"""Fresh-stream repeat of the sparse interventions and stock FP32 comparison."""
import sys

import numpy as np

from base import ROOT,digest,read
from report import Report,direct,loss
from score import EVAL
from specific import SITES

FILE=ROOT/"checks.npz"


def gather(ids):
    rows = []
    for i in ids:
        f = read("precision",i)
        s = read("repSparse",i)
        rows.append(dict(**f,siteL=s["siteL"],pairs=s["sitePairs"],actual=read("repScore",i)["L"],
                         hs=np.bytes_(digest(s)),hp=np.bytes_(digest(f))))
    return {k:np.stack([v[k] for v in rows]) for k in rows[0]}


def report(src,dev=False):
    x = src["actual"]
    print("\nREPEATED SITE INTERVENTION",digest(src))
    r = Report(len(x),2039100 if dev else 2031000)
    for j,k in enumerate(SITES):
        r.ordered("second stream "+k,src["pairs"][...,j,:])
        r.line("second stream "+k+" MSE / direct",
               loss(src["siteL"][:,:,j],x[:,[0,1],[1,0]]),loss(direct(x)))
    unit = src["pairs"][...,SITES.index("unit"),:]
    for name in ("early","omit","count","blind"):
        r.compare("second stream unit minus "+name,unit,src["pairs"][...,SITES.index(name),:])
    print("\nPRECISION CHECK")
    for k in ("dw","dy"):
        d = src[k]
        values = np.amax(d,axis=(1,2))
        print(k,"max over all arms by start, median 95th max and index",
              *np.quantile(values,[.5,.95,1]),values.argmax())
    changes = src["changes"]
    r.line("final choices differing due to precision",changes/EVAL)
    print("count/total",int(changes.sum()),"/",changes.size*EVAL,
          "starts any",int((changes.sum((1,2))>0).sum()),"max one arm",int(changes.max()))


if __name__=="__main__":
    if len(sys.argv)==1:
        with np.load(FILE) as f:
            report(dict(f))
    elif sys.argv[1]=="audit":
        from pulse import collect,FILE as pulse_file
        from decisions import FILE as choice_file
        for filename,raw in ((FILE,gather([0])),(pulse_file,collect([0])),
                             (choice_file,{k:v[None] for k,v in read("decisions",0).items()})):
            with np.load(filename) as f:
                for k,v in raw.items():
                    np.testing.assert_array_equal(f[k][:1],v)
            print("matched extra measurements",filename.name,0)
    elif sys.argv[1]=="collect":
        out = gather(range(128))
        if FILE.exists():
            with np.load(FILE) as f:
                assert digest(dict(f))==digest(out)
        else:
            np.savez_compressed(FILE,**out)
        report(out)
    else:
        report(gather([-1]),True)
