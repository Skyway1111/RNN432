"""Does the effect of recurrent scaling require motion of the center gradients?"""
from concurrent.futures import ThreadPoolExecutor
from functools import cache
import sys
from unittest.mock import patch

import numpy as np

from az import centers as c, overlap as o
from az.native import INT, F64, I32, kernel
from predict import forecast
from records import load, save, stats, DEV
from scores import Boot, fmt
from train import rates, NATIVE
from edits import POWER

H = np.array([512,2048,8192,16384])
T = 8192
MODE = np.repeat(np.arange(10,dtype=np.int32),2)
TAGS = ["stock","remove","double","flip_R","flip_U","R0","R0_remove","R0_double","R0_flip_R","R0_flip_U"]
N = 48


@cache
def run():
    return kernel(__file__, "transport", (INT,INT,F64,F64,F64,I32,F64), *o.FLAGS, "-mprefer-vector-width=512")


def inputs():
    # Reuse symmetric roots without conditioning on the recorded suffix.
    from train import ROOT
    d = np.load(ROOT/"sym8192p.npz") if DEV else load("sym8192p")
    pos = [list(d["names"]).index(k) for k in ["D-","D+"]]
    n = 6 if DEV else N
    offset = len(d["init"])-n if DEV else 0
    seed = np.arange(2380100,2380100+n) if DEV else d["seed"][:n]
    return seed, d["init"][offset:offset+n, pos]


def freeze():
    seed, states = inputs()
    p = []
    orig = c.curvature
    for i in range(10):
        policy = np.tile(POWER["R0"] if i>=5 else NATIVE, (len(seed)*2,1))
        def altered(*args):
            warp,drag = orig(*args)
            if i%5==1:
                warp *= 0.
            if i%5==2:
                warp *= 2.
            if i%5==3:
                warp[:,:4] *= 0.
                warp[:,4:] *= 2.
            if i%5==4:
                warp[:,:4] *= 2.
                warp[:,4:] *= 0.
            return warp,drag
        with patch.object(c,"curvature",altered):
            w,_,valid = forecast(states.reshape(-1,3,10),T,T+H,policy)
        assert valid.all()
        p.append(w.reshape(len(seed),2,len(H),10))
    save("transportp",seed=seed,init=states,p=np.stack(p,1),mode=MODE,tags=TAGS,h=H)


def one(seed, start):
    arms = len(MODE)
    w = np.tile(start,(10,1,1)).copy(order="C")
    info = np.zeros((arms,2))
    rng = np.random.default_rng([int(seed),16 if DEV else 17])
    t = T
    out = []
    for end in T+H:
        while t < end:
            n = min(256,end-t)
            data = rng.standard_normal((n,2,1024))
            run()(n,arms,rates()[t:],data,w,MODE,info)
            t += n
        out.append(w[:,0].copy())
    return np.stack(out,1).reshape(10,2,len(H),10), info


def observe():
    d = load("transportp")
    run()
    rates()
    out = []
    with ThreadPoolExecutor(1) as pool:
        for j in range(0,len(d["seed"]),2):
            b = pool.submit(one,d["seed"][j+1],d["init"][j+1])
            out.extend([one(d["seed"][j],d["init"][j]),b.result()])
    w,info = [np.stack(x) for x in zip(*out)]
    save("transport",seed=d["seed"],w=w,info=info)


def check():
    # Exact geometric variables via two complex-step derivatives in place of C++ algebra.
    from train import cpp
    seed, init = inputs()
    s = np.tile(init[:3].reshape(-1,3,10),(10,1,1))
    mode = np.repeat(np.arange(10,dtype=np.int32),6)
    x = np.random.default_rng([2398010,0]).normal(size=(8,2,1024))
    def row(a):
        d = a[8:]-a[6:8]
        return (a[2:6].reshape(2,2).T@d)*a[:2]*np.sign(a[:2].real)/(-a[:2]@d)
    def jac(w):
        return np.stack([row(w+1.e-18j*i).imag/1.e-18 for i in np.eye(10)],1)
    err = np.zeros(4)
    for t, data in enumerate(x,T):
        u = s.copy()
        cfg = np.array([POWER["R0"] if k>=5 else NATIVE for k in mode],np.int32)
        cpp().run(1,len(mode),rates()[t:],data,u,cfg,np.zeros((len(mode),7)))
        got = s.copy()
        run()(1,len(mode),rates()[t:],data,got,mode,np.zeros((len(mode),2)))
        for i,k in enumerate(mode):
            if k%5==0:
                continue
            w = s[i,0]
            g = (u[i,1]-.9*s[i,1])/.1
            D = 1./(np.sqrt(u[i,2])*rates()[t,2]+1.e-8)
            if k>=5:
                D[2:6] = np.exp(np.log(D[2:6]).mean())
            J = jac(w)
            b = w-D*(J.T@np.linalg.solve((J*D)@J.T,row(w)-np.sign(w[:2])))
            # Solve the 2x2 Jacobian in R for each sign to get ∂loss/∂c_j at fixed λ_j.
            def variables(a):
                r = a[2:6].reshape(2,2)
                d = a[8:]-a[6:8]
                j = np.argmax(a[:2].real)
                c0 = row(a)
                return np.r_[c0,-d[j]*(r[j]*a[:2]*np.sign(a[:2].real)+a[j]*c0)]
            M = np.stack([variables(w+1.e-18j*r).imag/1.e-18 for r in np.eye(10)[2:6]],1)
            force = np.linalg.solve(M.T,g[2:6])[:2]
            add = (jac(b)-J).T@force
            if k%5==2:
                add *= -1
            if k%5==3:
                add[2:6] *= -1
            if k%5==4:
                add[:2] *= -1
                add[6:] *= -1
            u[i,1] += .1*add
            u[i,0] -= rates()[t,0]*rates()[t,1]*D*.1*add
            err[3] = max(err[3],np.max(abs(J@(w-b)-row(w)+np.sign(w[:2]))))
        err[:3] = np.maximum(err[:3],np.max(abs(got-u),axis=(0,2)))
        s = got
    print("transport oracle 480 steps max W,m,v,projection residual",fmt(err))
    assert err.max()<1.e-11


def scores():
    d,q = load("transport"),load("transportp")
    np.testing.assert_array_equal(d["seed"],q["seed"])
    print("transport n",len(d["seed"]),"arm steps disabled",d["info"][:,:,0].sum(),
          "unformed endpoints",np.sum(~o.oriented(d["w"])))
    def gain(w):
        z = np.where(o.oriented(w),stats(w)[0],0.)
        return (z[:,:,1]-z[:,:,0])/.4
    y,p = gain(d["w"]),gain(q["p"])
    bt = Boot(len(y),2395050)
    print("modes, gain",fmt(H),"then forecast")
    for i,tag in enumerate(TAGS):
        print(tag,fmt(y[:,i].mean(0)),fmt(p[:,i].mean(0)))
    print("stock minus R0 by correction",fmt((y[:,:5,-1]-y[:,5:,-1]).mean(0)))
    gaps = y[:,:5,-1]-y[:,5:,-1]
    for i,(lo,hi) in enumerate([(.45,None),(-.12,.12),(1.1,None),(-.18,.18),(1.,None)]):
        bt.report("P10 stock−R0 "+TAGS[i], gaps[:,i],gt=lo,lt=hi)
    bt.report("P10 double−remove under ordinary scaling",y[:,2,-1]-y[:,1,-1],gt=.75)
    bt.report("P10 double−remove under R0",y[:,7,-1]-y[:,6,-1],lt=-.25)
    bt.report("P10 gain MSE/neutral",(y[:,:,-1]-p[:,:,-1])**2,(y[:,:,-1]-1.)**2,lt=.08)
    a = y[:,:,-1].reshape(len(y),2,5)
    b = p[:,:,-1].reshape(len(y),2,5)
    bt.report("P10 change MSE/zero within scale policy",
              ((a[:,:,1:]-a[:,:,:1])-(b[:,:,1:]-b[:,:,:1]))**2,(a[:,:,1:]-a[:,:,:1])**2)
    print("root mean sum of squared m-gradient edits by mode",
          fmt(np.sqrt(d["info"][:,:,1].reshape(len(y),10,2).mean((0,2)))))


if __name__ == "__main__":
    for step in sys.argv[1:]:
        if not step.startswith("--"):
            globals()[step]()
