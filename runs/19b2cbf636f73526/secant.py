"""Exploratory release-gradient diagnosis after opening all primary outcomes."""
from functools import lru_cache
import sys

import numpy as np
import torch
from scipy.special import log_softmax

import match
import results
import velocity
from base import POST, ROOT, START, digest, read, write
from geometry import sobol
from replay import labels
from train import gifts
from verify import check_response, neural

KINDS = ("probability", "copy", "Z", "N", "BFGS")
GRID = np.arange(5,13)*.1
FILE = ROOT/"diagnostic.npz"


@lru_cache
def design():
    x = torch.from_numpy(sobol(1858000,14))
    n,z = labels(x)
    return x, n, z


def forces(w, y):
    x,n,z = design()
    a = torch.tensor(w, requires_grad=True)
    b = torch.tensor(w+y, requires_grad=True)
    u,v = neural(a,x), neural(b,x)
    p,q = u.detach().softmax(1),v.detach().softmax(1)

    def grad(output,state,adjoint):
        return torch.autograd.grad(output,state,grad_outputs=adjoint/len(x),retain_graph=True)[0].numpy()

    def true_delta(label):
        target = torch.nn.functional.one_hot(label,10)
        return grad(v,b,q-target)-grad(u,a,p-target)

    return np.stack([grad(u,a,q-p), grad(v,b,q-p), true_delta(z), true_delta(n)])


def curves(h,p,y,forces,scales):
    hy = h @ y
    yz = y @ forces[2]
    sec = h if yz <= 0 else h-np.outer(hy,hy)/(y @ hy)+np.outer(forces[2],forces[2])/yz
    factors = np.r_[np.clip(scales,0.,1.5),1.,GRID]
    d = np.tile(y,(len(factors),1))
    m = np.zeros_like(d)
    out = [d @ hy/(y @ hy)]
    for eta in POST[:16]:
        g = (d @ h)*factors[:,None]
        g[4] = sec @ d[4]
        m = .9*m+.1*g
        d = (1-.001*eta)*d-eta*p*m
        out.append(d @ hy/(y @ hy))
    return np.stack(out,axis=1)


def match_exchange(seed, initial):
    spec = read("velocity",seed)
    observed = read("exchange",seed)
    k = int(spec["lag"])
    origin = velocity.logits(initial[0])
    impact = velocity.logits(initial[1])-origin
    p = np.exp(log_softmax(origin,axis=1))
    weight = p*(impact-(impact*p).sum(1,keepdims=True))
    outputs = [velocity.logits(observed[a][k]) for a in ("Z","P","mirror","scramble")]
    u,v = outputs[:2]
    lp = log_softmax(u,axis=1)
    out = []
    for j in (0,1):
        fit = slice(j*4096,(j+1)*4096)
        hold = slice((1-j)*4096,(2-j)*4096)
        goal = match.divergence(lp[fit],np.exp(lp[fit]),v[fit])
        result = []
        for candidate in outputs[1:]:
            diff = candidate-u
            c = 1 if candidate is v else match.calibrate(u[fit],diff[fit],goal)
            dv = diff[hold]*c
            edited = u[hold]+dv
            q = weight[hold]
            result.append([c,match.divergence(lp[hold],np.exp(lp[hold]),edited),
                           (q*dv).sum()/(q*impact[hold]).sum(),(edited.argmax(1)!=u[hold].argmax(1)).mean()])
        out.append(result)
    return np.mean(out,axis=0)


def diagnose(seed):
    p,h = check_response(seed)
    z,f = gifts(read("cut",seed),read("mask",seed))
    y = f[0].astype(float)-z[0]
    g = forces(z[0].astype(float),y)
    v = h @ y
    scales = g @ (p*v)/(v @ (p*v))
    norm = np.sqrt((g*g*p).sum(1)/(v @ (p*v)))
    l = curves(h,p,y,g,scales)
    np.testing.assert_allclose(l[10],read("pred",seed)["L_H"][:17],atol=1e-10)
    return dict(scale=scales,norm=norm,curve=l,positive=y@g[2]>0,
                controls=match_exchange(seed,(z[0],f[0])))


def collect():
    data = [read("diagnosis",s) for s in range(START,START+128)]
    raw = {k:np.stack([row[k] for row in data]) for k in data[0]}
    if FILE.exists():
        with np.load(FILE) as old:
            assert digest(raw)==digest(dict(old))
    else:
        np.savez_compressed(FILE,**raw)


def report():
    with np.load(FILE) as src:
        x = dict(src)
    d = results.Data(results.load())
    print("Exploratory post-outcome checks",digest(x))
    r = results.Report(d.n,1858100)
    scales = x["scale"]
    print("clipped low/high scalar corrections", (scales<0).sum(0),(scales>1.5).sum(0),
          "BFGS fallback",int((~x["positive"]).sum()))
    for j,label in enumerate(KINDS[:4]):
        r.line("force projection "+label,scales[:,j])
        r.line("force cosine "+label,scales[:,j]/x["norm"][:,j])
    r.line("Z residual projection beyond probability",scales[:,2]-scales[:,0])
    r.line("N−Z projection",scales[:,3]-scales[:,2])
    for name,truth in (("primary",d.x["score_L"][:,:17,0]),("repeat",d.x["score_L"][:,:17,2]),
                       ("native dose",d.x["dose"][:,0,:,0]),("eighth",d.x["dose"][:,1,:,0])):
        loss = ((truth[:,None,1:]-x["curve"][:,:,1:])**2).mean(2)
        grid = results.loo(loss[:,5:]).argmin(1)
        use = loss[np.arange(d.n),grid+5]
        print("LOO best factor counts",name,np.round(GRID,2),np.bincount(grid,minlength=len(GRID)))
        r.line(name+" LOO scalar/H",use,loss[:,10],f=results.ratio)
        for j,method in enumerate(KINDS):
            r.line(name+" "+method+"/H",loss[:,j],loss[:,10],f=results.ratio)
            r.line(name+" "+method+"/LOO scalar",loss[:,j],use,f=results.ratio)
    for j,name in enumerate(("P","mirror","scramble")):
        v = x["controls"][:,j]
        r.line(name+" held KL / P",v[:,1],x["controls"][:,0,1],f=results.ratio)
        r.line(name+" L at matched output dose",v[:,2])
        r.line(name+" change at matched output dose",v[:,3])


if __name__ == "__main__":
    if len(sys.argv)==1:
        report()
    elif sys.argv[1]=="collect":
        collect()
        report()
    else:
        for seed in range(*map(int,sys.argv[1:])):
            write("diagnosis",seed,**diagnose(seed))
