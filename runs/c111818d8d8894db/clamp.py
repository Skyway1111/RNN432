"""Counterfactual midpoint and second-moment controls on native-rate waves."""
import numpy as np
import torch
from az import response,zoo
from pulse import T,D,data,seed,restore,backward


def axes(b,i):
    V = b['V']
    h = V[:,1:]@b['even'][1:]
    h /= np.linalg.norm(h)
    pool = np.random.default_rng(seed(i,5)).choice([-1.,1.],size=(512,len(h)))*h
    sham = pool[np.argmin((pool@V[:,0])**2+(pool@h)**2)]
    return h,sham


@torch.no_grad()
def step(state, eta, age, ref):
    net,opt,_ = state
    for j,p in enumerate(net.parameters()):
        v = opt.state[p]
        p.mul_(1-.001*eta)
        m = v['exp_avg'].lerp_(p.grad,1-.9)
        own = v['exp_avg_sq'].mul_(.999).addcmul_(p.grad,p.grad,value=1-.999)
        den = own if ref is None else ref[j]
        norm = (den.sqrt()/(1-.999**age)**.5).add_(1e-8)
        p.addcdiv_(m,norm,value=-eta/(1-.9**age))


@torch.no_grad()
def edit(net,change):
    for p,c in zip(net.parameters(),torch.tensor(change,dtype=torch.float32).split([16,256,160])):
        p.add_(c.view_as(p))


def reference(rows,b,age):
    state = restore(b['root'],age)
    net,opt,_ = state
    native, vs = [],[]
    for x,y in rows:
        zoo.update(state,x,y)
        native.append(zoo.flat(net))
        vs.append([opt.state[p]['exp_avg_sq'].clone() for p in net.parameters()])
    return np.stack(native),vs


def pair(rows,b,age,force,native,vs,axis=None,replay=None):
    arms = [restore(b['root'],age) for _ in range(2)]
    F = torch.tensor(force/b['s'],dtype=torch.float32).split([16,256,160],dim=1)
    path,dose = [],[]
    for j,eta in enumerate(response.rates(D,age,T)):
        for k,state in enumerate(arms):
            backward(state[0],*rows[j])
            for p,f in zip(state[0].parameters(),F):
                p.grad.add_(f[j].view_as(p),alpha=1-2*k)
            step(state,eta,age+j+1,None if vs is None else vs[j])
        w = np.stack([zoo.flat(a[0]) for a in arms])
        if axis is not None:
            x = (w.mean(0)-native[j])/b['s']
            shift = -x@axis if replay is None else replay[j]
            dose.append(shift)
            for state in arms:
                edit(state[0],shift*axis*b['s'])
            w = np.stack([zoo.flat(a[0]) for a in arms])
        path.append(w)
    return np.stack(path,axis=1),np.array(dose)


def run(i,age,b,fore,arms=('FP','FQ'),check=False):
    rows = data(i,2,T)
    native,vs = reference(rows,b,age)
    h,sham = axes(b,i)
    out = dict(native=native,axis=h,sham=sham)
    for name in arms:
        for vkey,ref in [('',None),('V',vs)]:
            args = rows,b,age,fore[name+'dose'],native,ref
            if vkey or check:
                out[name+vkey],_ = pair(*args)
            w,dose = pair(*args,h)
            out[name+vkey+'C'] = w
            out[name+vkey+'S'],_ = pair(*args,sham,dose)
            out[name+vkey+'D'] = dose
    return out
