"""Reconstruct the forecast seal from archived arrays and resample the principal endpoints directly."""
import hashlib
import numpy as np
from study import HERE,load,digest

def restore(x,f,probe):
    arms=np.tile(x,(9,1,1,1))
    b,gain,h,z,gauge,_,_=f.T
    arms[1,:,0,272:]*=(z[-1]/z)[:,None]
    arms[2,:,0,272:]*=gain[:,None]
    arms[3,:,1]=0
    arms[6:,:,1]=0
    for l,r in [(0,16),(16,272),(272,432)]:
        value=x[2,2,l:r].mean()
        arms[4,:,2,l:r]=value
        arms[6:,:,2,l:r]=value
    arms[6,:,0,:16]*=gauge[:,None]
    arms[6,:,0,272:] *= (z[-1]/z/gauge)[:,None]
    arms[7:,:,0]=probe
    return arms

def verify(z):
    ref=(HERE/"seal.txt").read_text().splitlines()
    start=hashlib.sha256()
    assert np.array_equal(z["start"],5650000+np.arange(80))
    for i,seed in enumerate(z["start"]):
        states=restore(z["release"][i],z["factors"][i],z["probe0"][i])
        assert digest(states)==z["reset"][i]
        record=np.hstack([z[k][i].flatten() for k in ["sc","quart","mixedfit","factors"]]+[states.flatten()])
        h=digest(record)
        assert ref[i].split()[:2]==[str(seed),h]
        start.update(bytes.fromhex(h))
    print("All 80 release edits + prediction records restored, SHA256",start.hexdigest())
    assert start.hexdigest()=="6933a5cbc8118f8f6b888ac4ec9dbcc7eab59fc3bbd7663275e3febafa09f17b"
    x=z["checks"].sum(axis=-1)>=24576
    run=x[:,2:] & x[:,:-2] & x[:,1:-1]
    t=np.array([[next((512*(j+1) for j,v in enumerate(col) if v),24064) for col in row.T] for row in run])
    a=z["checks"][:,19].sum(axis=-1)/32768
    y=a[:,0]-a[:,1]
    r=z["extra"][:,-1,7].sum(axis=-1)/32768
    e=r[:,0]-r[:,1]
    values=np.stack([t[:,1]-t[:,0],t[:,2]-t[:,0],y,a[:,0]-a[:,2],e,e-.5*y,r[:,0]-r[:,2]],axis=1)
    pick=np.random.default_rng(5658500).integers(80,size=(20000,80))
    draws=values[pick].mean(1)
    print("Direct row bootstrap 5658500. H-E T, I-E T, E-H A, E-I A, refit E-H, minus half, refit E-I")
    print("means",values.mean(0))
    print("pointwise 95% intervals",np.percentile(draws,[2.5,97.5],axis=0))
    print("event counts E,H,I",(t<24064).sum(0))
    for i in [0,74]:
        print("audit ID",z["start"][i],"forecast A",z["sc"][i,4,:,0],"actual A",a[i],"T",t[i])

if __name__=="__main__":
    verify(load(HERE/"data.npz"))
