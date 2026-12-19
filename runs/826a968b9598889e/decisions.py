"""Supplementary common-trajectory information controls for exact direct changes."""
import sys

import numpy as np

from base import ROOT,TIMES,digest,read,write
from report import Report,f1
from score import Scores,counts

KEYS = ("blind","atA","oppositeResidual","independentResidual","wrongDelta","BFGS","scalar","knownZ")
FILE = ROOT/"answers.npz"


def test(i):
    trial, repeat, forecast,raw = (read(k,i) for k in ("trial","repeat","pred","score"))
    ev = Scores(read("cut",i),2039000 if i<0 else 2030000)
    f = np.empty((2,len(TIMES),len(KEYS),4),int)
    classes = np.empty((2,len(TIMES),len(KEYS),3,3,3),int)
    # Z, N, and every other position. Hits always require the exact positions.
    def category(y):
        return np.where(y==ev.z,0,np.where(y==ev.n,1,2))
    def bins(a,b,mask):
        return np.bincount((3*category(a)+category(b))[mask],minlength=9).reshape(3,3)
    for j,t in enumerate(TIMES):
        real = trial["w"][:,:,t]
        q = forecast["w"][:,:,t]
        d = forecast["d"][:,t]
        res = real[:,0]-q[:,0]
        for u in (0,1):
            _,z,n = real[u]
            a,b = map(ev.choice,(z,n))
            pred = q[u,1:]
            base = real[u,0]
            setups=(pred,pred+res[u],pred+res[1-u],pred+repeat["w"][u,0,t]-q[u,0],
                    base+(q[1-u,1:]-q[1-u,0]),base+d[8:10],base+d[2:4],np.array([z,z+(pred[1]-pred[0])]))
            for k,w in enumerate(setups):
                p,r = map(ev.choice,w)
                f[u,j,k]=counts(a,b,p,r)
                actual = a!=b
                hit = actual&(a==p)&(b==r)
                classes[u,j,k]=np.stack([bins(a,b,actual),bins(p,r,p!=r),bins(a,b,hit)])
            np.testing.assert_array_equal(f[u,j,0],raw["dirPairs"][u,j,0])
            np.testing.assert_array_equal(f[u,j,-1],raw["dirPairs"][u,j,4])
    return dict(pairs=f,classes=classes)


def collect():
    rows = [read("decisions",i) for i in range(128)]
    out = {k:np.stack([v[k] for v in rows]) for k in rows[0]}
    if FILE.exists():
        with np.load(FILE) as f:
            assert digest(out)==digest(dict(f))
    else:
        np.savez_compressed(FILE,**out)


def report(data,dev=False):
    y = data["pairs"]
    print("\nEXPLORATORY INFORMATION CONTROL",digest(data))
    print("direct ordered pairs conditional on common path information")
    r = Report(len(y),2039100 if dev else 2031000)
    for j,k in enumerate(KEYS):
        r.ordered(k,y[...,j,:])
        if j!=1:
            r.compare("atA minus "+k,y[...,1,:],y[...,j,:])
        print("F1 +4,+8,+16",np.round(f1(y[:,:,:,j].sum((0,1))),6))
    print("choice class transitions on disagreements pooled over t=4,8,16 and both U")
    print("Rows give origin Z,N,other. Columns give target Z,N,other. Counts are example comparisons.")
    for j in (0,1,2,3,7):
        for k,label in enumerate(("observed","forecast","exact position hits")):
            if j and k==0:
                continue
            print(KEYS[j],label)
            print(data["classes"][:,:,:,j,k].sum((0,1,2)))


if __name__=="__main__":
    if len(sys.argv)==1:
        with np.load(FILE) as f:
            report(dict(f))
    elif sys.argv[1]=="collect":
        collect()
        with np.load(FILE) as f:
            report(dict(f))
    elif sys.argv[1]=="dev":
        report({k:v[None] for k,v in test(-1).items()},True)
    else:
        for i in range(*map(int,sys.argv[1:])):
            write("decisions",i,**test(i))
