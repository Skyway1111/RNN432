"""Independent posterior formula, Torch autograd, reverse over reverse and AdamW."""
from itertools import combinations
from time import process_time
import sys

import numpy as np
from scipy.special import ndtr
import torch

from base import AGE, A, R, O, DEN, D, UNIT, answer, normal, panel, read, seed
from flow import ETA, Point, inputs, integrate, inv, matrices, project, step, tangent
from lesson import triple

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def exact(x):
    """Centered exceedance polynomial, independently of posterior inclusion."""
    u = ndtr(x)
    B = u**8*(7/8-u)
    C = u**7*(1-9*u/8)
    g = (7-9*u)*u**6
    out = np.zeros_like(x)
    for i,j in combinations(range(8),2):
        coeffs = []
        for m,n,k in ((i,j,8),(j,i,8),(8,i,j)):
            a,b,c = u[:,m],u[:,n],u[:,k]
            f = g[:,m]*(a-(b<=a))*(a-(c<=a))
            h = 1/360+B[:,n]+B[:,k]-np.where(b>c,C[:,n],C[:,k])
            coeffs.append(f-h)
        q = -sum(coeffs)/7
        out += q[:,None]
        for m,f in zip((i,j,8),coeffs):
            out[:,m] += f-q
    return out


def cpu_loss(w,x,y,T,mode="V",at=None):
    a,r,o = matrices(w)
    h = torch.zeros((len(x),16),dtype=w.dtype)
    for j in range(9):
        hh = h@r.T + x[:,j:j+1]*a
        h = torch.relu(hh)
        if at:
            h = h.detach() + (hh-hh.detach())*at[j]
    b = h@r.T
    s = b+x[:,9:]*a
    v = s.abs()/2
    u = torch.relu(s)
    if at:
        v = v.detach() + (s-s.detach())*(at[-1]-.5)
        u = u.detach() + (s-s.detach())*at[-1]
    if mode in ("I","E","B","K"):
        ratio = b/a.abs()
        C = b*torch.erf(ratio/np.sqrt(2))/2 + a.abs()*torch.exp(-.5*ratio.square())/np.sqrt(2*np.pi)
        v = {"I":C,"E":v-C,"B":b.abs()/2,"K":C-b.abs()/2}[mode]
    if mode=="T":
        v=u
    if mode=="L":
        v=s/2
    return torch.nn.functional.cross_entropy(u@o.T,y), ((v@o.T)*T).sum()/len(x)


def diff(a,b,atol=5e-12):
    np.testing.assert_allclose(a,b,rtol=3e-12,atol=atol)
    return np.max(abs(a-b))


def check(i):
    s = read("start",i)["state"]
    x,y = next(inputs(i,2,1))
    T = triple(x)
    print("prefix",i,seed(i,0),seed(i,2),"triple",diff(exact(x),T),abs(T.sum(1)).max())
    a = Point(s[0],x)
    w = torch.tensor(s[0],requires_grad=True)
    direction = torch.tensor(normal(seed(i,16),44).ravel()[:432])
    g = a.ce(y)
    pt = list(map(torch.tensor,(x,y,T)))
    def grad(f):
        return torch.autograd.grad(f,w,create_graph=True,retain_graph=True)[0]
    loss,aux = cpu_loss(w,*pt)
    dg = a.product(direction.numpy(),y)
    print("CE Hessian",diff(g,grad(loss).detach().numpy()),
          diff(dg,grad(grad(loss)@direction).detach().numpy(),5e-10))
    errors = {}
    for mode in ("V","T","I","E","L","B","K"):
        f = grad(cpu_loss(w,*pt,mode)[1]).detach().numpy()
        errors[mode] = diff(a.force(T,mode),f)
    print("force",errors)
    print("identities",diff(a.force(T,"V"),a.force(T,"I")+a.force(T,"E")),
          diff(a.force(T,"T"),a.force(T,"V")+a.force(T,"L")),
          diff(a.force(T,"I"),a.force(T,"B")+a.force(T,"K")))
    p = inv(s[2],0)
    f,l = a.force(T,split=True)
    rem = f-project(f,g,p)
    print("scalar orthogonal",abs((p*g)@rem),diff((p*(g+rem))@(g+rem),(p*(g-rem))@(g-rem)))
    d = np.random.default_rng(seed(i,16)).normal(size=s.shape)*np.maximum(abs(s),1e-10)
    z = step(s,g,0)
    ds = tangent(d,g,dg,z,0)
    e = 1e-8
    actual = (step(s+e*d,g+e*dg,0)-step(s-e*d,g-e*dg,0))/(2*e)
    print("Adam tangent",diff(actual,ds,1e-6))
    for name,call in [("forward",lambda:Point(s[0],x)),("CE",lambda:a.ce(y)),("F",lambda:a.force(T)),
                      ("I",lambda:a.force(T,"I")),("hvp",lambda:a.product(direction.numpy(),y)),
                      ("T",lambda:triple(x))]:
        t = process_time()
        for _ in range(20):
            call()
        print("ms",name,round(50*(process_time()-t),4))


if __name__=="__main__":
    for i in map(int,sys.argv[1:]):
        check(i)
