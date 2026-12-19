"""Secondary strong control. Fit to actual unlabelled pairs of shifted states."""
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import schur

from assay import archive
from features import CYCLE
from phase import Geometry, K, forward, length, run_net, target_shift, unpack
from report import bootstrap, ci

ROOT = Path(__file__).resolve().parent
I = np.eye(16)


def shifted(x,p):
    out = x.copy()
    out[:,p] = x[:,:K]
    return out


def best_displacement(x,y):
    # Whiten the regressors. Truncating the cross-product SVD is optimal in squared loss.
    d,V = np.linalg.eigh(x.T@x)
    assert min(d)>0
    L = (V/np.sqrt(d))@V.T
    A,s,B = np.linalg.svd((y-x).T@x@L)
    return {f"linear{k}": I+(A[:,:k]*s[:k])@B[:k]@L for k in (2,6,12,16)}


def learn(x,y):
    M = y.T@x
    A,s,B = np.linalg.svd(M)
    A[:,-1] *= np.sign(np.linalg.det(A@B))
    Q = A@B
    T,V = schur(Q,output="real")
    parts = []
    finite = np.zeros_like(I)
    for i in range(0,16,2):
        # Generic trained cases have eight conjugate pairs.
        R = T[i:i+2,i:i+2]
        U = V[:,i:i+2]
        angle = np.arctan2(R[1,0],R[0,0])
        delta = U@(R-np.eye(2))@U.T
        gain = (M*delta).sum()
        parts.append((gain,abs(angle),delta))
        a = np.round(angle*K/(2*np.pi))*2*np.pi/K
        finite += U@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])@U.T
    parts.sort(key=lambda z:z[0],reverse=True)
    np.testing.assert_allclose(I+sum(e[2] for e in parts),Q,atol=1e-9)
    assert np.linalg.norm(np.linalg.matrix_power(finite,K)-I)<1e-8
    return Q,parts,finite


def fit(w,b,x,p):
    g=Geometry(w,b)
    def q(z):
        return g.read(forward(w,z[:,:K]))
    # Constrain the reverse experiment to be the same rotation transposed.
    u=q(b)
    A=np.vstack([u,q(shifted(b,p.argsort()))])
    B=np.vstack([q(shifted(b,p)),u])
    Q,parts,finite=learn(A,B)
    sums={}
    def add(key,n,d):
        sums[key]=sums.get(key,np.zeros(2))+(n,d)
    add("peakGain",parts[0][0],sum(e[0] for e in parts))
    add("closure",np.linalg.norm(np.linalg.matrix_power(Q,K)-I)**2,16)
    for j,(_,angle,_) in enumerate(parts):
        add(f"angle{j+1}",np.degrees(angle),1)
    c=run_net(w,x)
    z=q(x)
    for sign in (1,-1):
        perm=p if sign==1 else p.argsort()
        dest=np.arange(K)
        for steps in (1,2,3):
            dest=perm[dest]
            xp=shifted(x,dest)
            target=q(xp)
            y=np.argsort(-xp,axis=1)[:,1]
            star=run_net(w,xp)
            changed=star!=c
            err=changed&(star!=y)
            operators={"full":np.linalg.matrix_power(Q,steps*sign),
                       "periodic":np.linalg.matrix_power(finite,steps*sign)}
            if steps==1:
                operators.update(best_displacement(A,B) if sign==1 else best_displacement(B,A))
                for count in [1,3,6]:
                    P=I+sum(plane[2] for plane in parts[:count])
                    operators[f"pairs{count}"]=P if sign==1 else P.T
            edits={name:z@(r-I).T for name,r in operators.items()}
            if steps==1:
                full=edits["full"]
                for alt in ("pairs1","linear2"):
                    D=edits[alt]
                    l,a=length(full),length(D)
                    edits["shortFull_"+alt]=full*np.minimum(1,a/l.clip(min=1e-15))
                    edits["short_"+alt]=D*np.minimum(1,l/a.clip(min=1e-15))
            for name,dz in edits.items():
                prefix=f"{steps}/{name}/"
                h=forward(w,x[:,K:],g.write(z+dz))
                pred=(h@w[2].T).argmax(1)
                hit=pred==star
                add(prefix+"recall",hit[changed].sum(),changed.sum())
                add(prefix+"err",hit[err].sum(),err.sum())
                add(prefix+"F1",2*hit[changed].sum(),changed.sum()+(pred!=c).sum())
                add(prefix+"Q",((target-z)**2).sum()-((target-z-dz)**2).sum(),((target-z)**2).sum())
                add(prefix+"dose",np.sum(dz**2),len(dz))
    return sums


def main(dev):
    n = 5 if dev else 80
    b = np.random.default_rng(1879200 if dev else 1871000).normal(size=(32768,10))
    x = np.vstack([np.random.default_rng((1879210 if dev else 1870000)+i).normal(size=(8192,10)) for i in range(2)])
    if not dev:
        weights=np.load(ROOT/"ordinary.npz")
    data=[]
    for i in range(n):
        w=archive(i,16384) if dev else unpack(weights[str(1860000+i)][2].astype(float))
        row={}
        for kind,p in (("cycle",target_shift(1)),("arbitrary",CYCLE)):
            row.update({kind+"/"+key:value for key,value in fit(w,b,x,p).items()})
        data.append(list(row.values()))
    v=bootstrap(list(row),np.array(data)[:,None])
    print("Calibration-state control at 16384, paired covariance plus and inverse. Order by calibration gain.")
    for k in ("cycle","arbitrary"):
        r=lambda s:v[k+"/"+s]
        print(k,"best share",ci(r("peakGain")),"mean squared closure error",ci(r("closure")))
        print("angles",*(ci(r("angle"+str(i))) for i in range(1,9)))
        print("full minus best pair",ci(r("1/full/recall")-r("1/pairs1/recall")))
        print("step map recall wrong F1 Q relative to identity mean squared dose")
        for key in row:
            if key.startswith(k+"/") and key.endswith("/recall"):
                base=key[:-6]
                print(base,*(ci(v[base+stat]) for stat in ("recall","err","F1","Q","dose")))
    for j in (1,2,3):
        print("natural minus arbitrary",j,ci(v[f"cycle/{j}/full/recall"]-v[f"arbitrary/{j}/full/recall"]))


if __name__=="__main__":
    main("--dev" in sys.argv)
