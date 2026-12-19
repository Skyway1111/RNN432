"""Post-lock numerical sensitivity. The scored forecasts remain unchanged."""
from unittest.mock import patch
import numpy as np

import drift
from trial import TMP,AGE,reset,geom
from study import sample
from law import pressure
from check_law import reference


def check(folder,age):
    seeds,z=sample(folder,age)
    # Fixed first sixteen per age, all seven native laws and both reset states.
    z=z[:16]
    n=len(z)
    with np.load(folder/f"forecast{age}.npz") as f:
        arms=list(f["arms"])
        keys=[k for k in arms if k[0] in "IZ"]
        locked=f["model"][:n,:,[arms.index(k) for k in keys]]
    x=np.stack([z if k[0]=="I" else reset(z) for k in keys],1)
    law=np.tile(["NLHSQAB".index(k[1]) for k in keys],n)
    natural_field=drift.field
    def fine(*args):
        return natural_field(*args,nodes=88)
    with patch.object(drift,"field",fine):
        new,_,_=drift.integrate(x.reshape(-1,3,10),age,law)
    new=new.reshape(n,len(keys),-1,10).transpose(0,2,1,3)
    e=new-locked
    w=geom(new)[6]-geom(locked)[6]
    print(age,n,"88 vs locked max/rms W width",abs(e).max(),np.mean(e**2)**.5,abs(w).max(),np.mean(w**2)**.5)
    w=z[:,0]
    gold=reference(w,128)[0][:,3]
    a,p,ab,l,h,c,width,lam=geom(w)
    grid=np.full(n,3)
    for nodes in (48,128):
        exact=pressure(ab,c,lam,grid,nodes=nodes)
        print(age,n,"shell angular nodes",nodes,"minimum force",gold.min(),
              "relative max",abs(exact/gold-1).max())


if __name__=="__main__":
    for t in AGE:
        check(TMP/"held",t)
