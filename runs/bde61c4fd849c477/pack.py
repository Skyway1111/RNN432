"""Compact replayable data. Keep all scheduled W, fork W and release W,m,v."""
import sys
from pathlib import Path
import numpy as np
from study import HERE,load,digest,cost

def row(i):
    def read(name):
        return load(HERE/".tmp"/f"{name}{i}.npz")
    a=read("prefix")
    p=read("pre")
    b=read("tail")
    w=a.pop("states")
    u=p.pop("out")
    np.testing.assert_array_equal(w[-1],u[0])
    np.testing.assert_array_equal(w[:,:,0],b["native"][:len(w)])
    assert i==int(a["i"])
    assert np.all((0<=b["checks"]) & (b["checks"]<=16384))
    return dict(**a,**p,**b, release=w[-1],probe0=u[7,:,0],prehash=digest(w),reset=digest(u))

def stack(n):
    v=[row(i) for i in range(n)]
    return {k:np.stack([z[k] for z in v]) for k in v[0]}

if __name__=="__main__":
    n=int(sys.argv[1])
    dst=Path(sys.argv[2]) if len(sys.argv)>2 else HERE/"data.npz"
    data=stack(n)
    np.savez_compressed(dst,**data)
    print("starts",n,"shapes and data digests")
    for k,v in data.items():
        print(k,v.shape,v.dtype,digest(v))
    cost()
