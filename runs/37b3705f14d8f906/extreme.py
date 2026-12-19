"""Independent automatic differentiation through both moments at the largest misses."""
import sys
import numpy as np
import torch
from audit import choices
from base import R, O, read, seed
from check import exact


def loss(w,x,y,T,dose):
    a,r,o = w[:16],w[R].reshape(16,16),w[O].reshape(10,16)
    h = torch.zeros_like(a)
    for token in x.T:
        s = h@r.T+token[:,None]*a
        h = s.relu()
    ce = torch.nn.functional.cross_entropy(h@o.T,y)
    return ce-dose*torch.sum(s.abs()@o.T*T)/(2*len(x))


def adam(s,dose):
    w,m,v = s.unbind()
    g = torch.func.grad(loss)(w,x,y,T,dose)
    m = .9*m+.1*g
    v = .999*v+.001*g.square()
    lr = .01*t/16384*.01**(2*t/2**20)
    p = torch.sqrt(v/(1.-.999**(t+1)))
    return torch.stack(((1-.001*lr)*w-lr*m/((1-.9**(t+1))*(1.e-8+p)),m,v))


if __name__=="__main__":
    zero = torch.zeros((),dtype=torch.double)
    for i in map(int,sys.argv[1:]):
        choices(i)
        p = read("matched2_",i)
        a = read("trial2_",i)["states"][:,0]
        u = torch.tensor(read("start",i)["state"])
        pair = torch.stack((u,u))
        v0 = u[2].numpy()
        du = torch.zeros_like(u)
        rng = torch.Generator().manual_seed(seed(i,2))
        for k in range(128):
            t = 4096+k
            x = torch.randn((1024,10),generator=rng).double()
            T = torch.tensor(exact(x.numpy()))
            y = x.argsort(dim=1,stable=True)[:,-2]
            u,du = torch.func.jvp(adam,(u,zero),(du,zero+1))
            pair = torch.stack([adam(pair[0],zero+1),adam(pair[1],zero-1)])
            if k+1 in (4,16,64,128):
                j = (4,16,64,128).index(k+1)
                d = p["d"][j,2]
                idx = abs(d).argmax()
                actual = (a[j,0,0]-a[j,1,0])/2
                errors = [np.max(abs(u.numpy()-p["w"][j])),np.max(abs(du[0].numpy()-d)),
                          np.max(abs(pair.numpy()-a[j]))]
                print("tail AD",i,k+1,"max error N, derivative, V forks",*errors)
                print("tail coordinate",i,k+1,idx,"v0",v0[idx],"max ordinary g",abs(p["g"][:k+1,idx]).max(),
                      "rms force",np.mean(p["f"][:k+1,idx]**2)**.5,"smooth",d[idx],"V",actual[idx])
                assert np.isfinite(errors).all()
