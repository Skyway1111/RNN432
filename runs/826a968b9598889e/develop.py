"""Separate calibration on all 16 development starts. No held data."""
import numpy as np
from base import read, write
from predict import GRID
from score import NATIVE, DIRECT, AUX


def load(stage, keys):
    rows = [read(stage,i) for i in range(-16, 0)]
    return [np.stack([r[k] for r in rows]) for k in keys.split()]


def mse(a):
    return (a[...,1:]**2).mean()


def report():
    L,Q,F,X,P,C,N,D,A = load("score", "L dynamic fixed aux auxPairs copy natPairs dirPairs direct")
    grid, m, f, k = load("pred","grid L first s")
    t = L[:,[0,1],[0,1]]
    err = ((grid[:,None,:,1:]-t[:,:,None,1:])**2).mean((0,3))
    opt = err.argmin(1)
    fit = grid[:,opt]
    print("dev scales", GRID[opt], "grid errors",err.min(1))
    write("calib",0,scale=GRID[opt], curve=L.mean(0), err=err)
    print("force", k.mean(0))
    print("sign", (np.sign(L[:,:,1,1]-L[:,:,0,1])==np.sign(f[:,:,1]-f[:,:,0])).mean())
    print("direct at fixed & live", (F[:,:,1,1]-F[:,:,0,1]).mean(),(L[:,:,1,1]-L[:,:,0,1]).mean())
    print("L four cells",L.mean(0))
    d = L[:,:,1]-L[:,:,0]
    drift = L[:,1]-L[:,0]
    print("D, C, native", mse(d), mse(drift),mse(t[:,1]-t[:,0]))
    for name,q in (("none",np.zeros_like(L)),("H",m[:,None,[0]]),("fit",fit[:,None]),
                   ("BFGS",m[:,None,8:10]),("proj",m[:,None,4:6]),("dynamic",Q),
                   ("mean",L.mean(0,keepdims=True)),("fixed",F)):
        q = np.broadcast_to(q,L.shape)
        n = q[:,[0,1],[0,1]]
        print(name,*[round(mse(x),6) for x in [n-t, n[:,0]-t[:,0], n[:,1]-t[:,1], q-L,
              q[:,:,1]-q[:,:,0]-d, q[:,1]-q[:,0]-drift, q[:,::-1]-L,q[:,:,::-1]-L]])
    print("copy MSE H, sec-copy",mse(C-m[:,0]),mse(C-m[:,15]))
    for names,p in ((NATIVE,N),(DIRECT,D),(AUX,P)):
        e = p.sum((0,1,2))
        print("change",e[0,2]/(16*2*3*4096))
        for name,r in zip(names,e):
            print(name,round(2*r[0]/sum(r[1:3]),4),r)
    print("direct change", A[:,:,:,1].mean((0,1)))
    for j,name in enumerate(AUX):
        u = X[:,:,j]-L[:,[0,1],[1,0]]
        print(name,"direct residual / direct",round(mse(u)/mse(d),4))


if __name__ == "__main__":
    np.set_printoptions(precision=4,suppress=True)
    report()
