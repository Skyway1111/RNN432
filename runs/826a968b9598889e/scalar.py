"""Exploratory scalar controls, including privileged calibration on a second suffix."""
import sys

import numpy as np
from scipy.linalg import eigh

from base import CUT,POST,ROOT,T,digest,read
from flow import inverse
from predict import GRID
from report import Report,diagonal,loss,mean

FILE=ROOT/"scalar.npz"


def compute(i):
    c = read("cut",i)
    p = read("pred",i)
    w,m,v = c["A"]
    s = np.sqrt(inverse(v,CUT))
    eig,q = eigh(p["h"]*np.outer(s,s))
    z = (c["B"][0]-w)/s
    share = eig*(q.T @ z)**2
    share /= share.sum()
    x = np.ones((len(GRID),len(eig)))
    u = 0.
    result = [x @ share]
    for t,eta in enumerate(POST[:T]):
        u = .9*u+.1*(GRID[:,None]*eig)*x
        x -= eta*(.001*x+u/(1-.9**(CUT+t+1)))
        result.append(x @ share)
    curves = np.stack(result,axis=1)
    check = np.array([curves[np.argmin(abs(GRID-k))] for k in p["scales"][:4]])
    err = np.max(abs(check-p["L"][:4]))
    if err>1e-9:
        raise AssertionError((i,err))
    return curves, err


def stats(ids):
    row = [compute(i) for i in ids]
    curves = np.stack([v[0] for v in row])
    fit = np.stack([read("pred",i)["L"][2:4] for i in ids])
    truth = np.stack([diagonal(np.stack([read(k,i)["L"] for i in ids])) for k in ("score","repScore")])
    full = np.stack([diagonal(np.stack([read(k,i)["dynamic"] for i in ids])) for k in ("score","repScore")])
    sq = np.mean((truth[:,:,:,None,1:]-curves[None,:,None,:,1:])**2,-1)
    choices = np.stack([(sq.sum(1,keepdims=True)-sq).argmin(-1),sq[::-1].argmin(-1),sq.argmin(-1)])
    errors = np.stack([np.take_along_axis(sq,a[...,None],axis=-1)[...,0] for a in choices])
    return dict(choices=choices,errors=errors,fit=fit,truth=truth,full=full,h=curves[:,np.argmin(abs(GRID-1))],
                peak=np.array([v[1] for v in row]))


def report(d,dev=False):
    n=len(d["peak"])
    print("\nEXPLORATORY SCALAR CALIBRATION",digest(d))
    print("max 4-curve discrepancy",d["peak"].max())
    r=Report(n,2039100 if dev else 2031000)
    h=d["h"]
    for j,stream in enumerate(("first","second")):
        z,q=d["truth"][j],d["full"][j]
        for u,name in enumerate("ZN"):
            y=z[:,u]
            err=loss(y,h)
            print(stream,name,"fraction H better than zero",np.mean(err<loss(y)))
            for a,b in ((1,5),(5,9),(9,17),(1,17)):
                x=y[:,a:b]
                p=h[:,a:b]
                tag=f"{stream} {name} {a}..{b-1} "
                n2=mean(x*x)
                r.line(tag+"H/zero",mean((x-p)**2),n2)
                r.line(tag+"predicted / true power",mean(p*p),n2)
                r.line(tag+"signed overlap / true power",mean(x*p),n2)
                r.line(tag+"cosine",np.stack([mean(p*p),mean(x*x),mean(p*x)],1),
                       fun=lambda v:v[...,2]/np.sqrt(v[...,0]*v[...,1]))
            for k,case in enumerate(("LOO","second-stream oracle" if j==0 else "first-stream oracle","same-stream oracle")):
                sel=d["choices"][k,j,:,u]
                e=d["errors"][k,j,:,u]
                label=f"{stream} {name} {case}"
                print(label,"median c and range",np.median(GRID[sel]),GRID[sel].min(),GRID[sel].max())
                r.line(label+" / fixed c",e,loss(y,d["fit"][:,u]))
                r.line(label+" dynamic / scalar",loss(y,q[:,u]),e)
            r.line(stream+" "+name+" other true stream / H",loss(y,d["truth"][1-j,:,u]),err)
            r.line(stream+" "+name+" dynamic / other true stream",loss(y,q[:,u]),loss(y,d["truth"][1-j,:,u]))
            r.line(stream+" "+name+" dynamic / H",loss(y,q[:,u]),err)
            # Leave-one-start-out range of the pooled H vs zero comparison.
            a,b=err,loss(y)
            loo=(a.sum()-a)/(b.sum()-b)
            print(stream,name,"drop-one H/zero range",loo.min(),loo.max())


if __name__=="__main__":
    if len(sys.argv)==1:
        with np.load(FILE) as f:
            report(dict(f))
    elif sys.argv[1]=="audit":
        row=stats([0])
        curves,_=compute(0)
        with np.load(FILE) as f:
            for key in ("fit","h","peak"):
                np.testing.assert_array_equal(row[key],f[key][:1])
            for key in ("truth","full"):
                np.testing.assert_array_equal(row[key],f[key][:,:1])
            np.testing.assert_array_equal(row["choices"][1:],f["choices"][1:,:,:1])
            selected=curves[f["choices"][:,:,0]]
            err=np.mean((selected[...,1:]-row["truth"][:,0,:,1:])**2,-1)
            np.testing.assert_array_equal(err,f["errors"][:,:,0])
        print("matched scalar curves and selected errors",0)
    elif sys.argv[1]=="collect":
        out=stats(range(128))
        if FILE.exists():
            with np.load(FILE) as f:
                assert digest(dict(f))==digest(out)
        else:
            np.savez_compressed(FILE,**out)
        report(out)
    else:
        values,err=compute(-1)
        print("dev scalar",values.shape,err)
