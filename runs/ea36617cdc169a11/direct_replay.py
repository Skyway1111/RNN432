"""Independent reversal construction and complex-step center transport on the stock kernel."""
import numpy as np
from az import overlap as o
from records import load
from replay import stock


def reflect(s):
    w = s[0]
    p,n = w[:2].argmax(),w[:2].argmin()
    geo = o.solve(w[None])
    z = s.copy()
    a,b = abs(w[[p,n]])
    d = w[8:]-w[6:8]
    ctr = .5*(w[8:]+w[6:8])
    new = z[0]
    new[[p,n]] = b,-a
    dn = -d[::-1]
    new[6:8],new[8:] = ctr-dn/2,ctr+dn/2
    for h,j in enumerate([p,n]):
        l,c = geo["lambda0"][0,h],geo["cut"][0,h]
        low,high = c-l/(b*abs(d[n])), c+l/(a*abs(d[p]))
        new[2+2*p+j] = -low*b/abs(new[j])
        new[2+2*n+j] = high*a/abs(new[j])
    return z


def verify_reversals():
    prefix = load("pair_prefix")
    d = load("pair")
    for j in (0,7):
        t = prefix["t"][j]
        e = []
        for k,seed in enumerate(d["seed"][:4]):
            s = prefix["state"][np.flatnonzero(prefix["seed"]==seed)[0],j]
            x = np.stack([s,s,reflect(s),reflect(s)])
            for v in (x[1,2], x[3,2]):
                v[:2]=v[:2][::-1].copy()
                v[6:]=v[6:].reshape(2,2)[:,::-1].ravel()
            w = stock(x, seed,t,t+np.array([1024,4096]),250+j)[:,:,0]
            e.append(np.max(abs(w-d["w"][k,j])))
        print("P9 stock + swapped gate roots first four",t,"max W errors",*e)
        assert max(e)<1.e-8


def jac(w):
    # Reconstruct c as the weighted average of two gate roots in each sender column.
    a = w[:,None,:]+np.eye(10)*1.e-20j
    inputs = a[:,:,:2]
    r = a[:,:,2:6].reshape(len(w),10,2,2)
    d = a[:,:,8:]-a[:,:,6:8]
    S = -inputs*d
    src = inputs*np.sign(inputs.real)
    roots = -r*src[:,:,None,:]/inputs[:,:,:,None]
    c = (S[:,:,:,None]*roots).sum(2)/S.sum(2,keepdims=True)
    return c[:,0].real,c.imag.transpose(0,2,1)/1.e-20


def verify_transport():
    d, obs = load("transportp"), load("transport")
    modes = np.repeat(np.arange(10),2)
    state = np.tile(d["init"][0],(10,1,1)).copy(order="C")
    rng = np.random.default_rng([int(d["seed"][0]),17])
    none = np.zeros(len(state),np.int32)
    t = 8192
    edits = np.array([[0,0],[1,1],[-1,-1],[1,-1],[-1,1]])[modes%5]
    mask = edits[:,[0,0,1,1,1,1,0,0,0,0]]
    for j,stop in enumerate(t+d["h"]):
        while t<stop:
            w = state[:,0].copy()
            m = state[:,1].copy()
            o.advance(t,state,none,rng.standard_normal((1,2,1024)),np.zeros(1,np.int32))
            g = (state[:,1]-.9*m)*10
            D = 1./(np.sqrt(state[:,2]/(1-.999**(t+1)))+1.e-8)
            D[10:,2:6] = np.exp(np.log(D[10:,2:6]).mean(1,keepdims=True))
            c,J = jac(w)
            e = (c-np.sign(w[:,:2]))[:,:,None]
            R = (D[:,None]*J).transpose(0,2,1)
            b = w-(R@np.linalg.solve(J@R,e))[:,:,0]
            h = -(g[:,2:6].reshape(-1,2,2)*w[:,:2,None]).sum(1)/abs(w[:,:2])
            add = ((jac(b)[1]-J)*h[:,:,None]).sum(1)*mask
            state[:,1] += .1*add
            lr = .04/np.sqrt(2)*min(t/16384,1.)*max(.01,.01**(2*t/1048576))
            state[:,0] = w*(1-.001*lr)-lr*D*state[:,1]/(1-.9**(t+1))
            t += 1
        ref = obs["w"][0,:,:,j].reshape(-1,10)
        err = np.max(abs(ref-state[:,0]))
        print("P10 independent stock loop + complex-step correction",d["seed"][0],
              "20 arms age",stop,"max W error",err,flush=True)
        assert err < 1.e-8


if __name__ == "__main__":
    verify_reversals()
    verify_transport()
