"""Autodiff check of tied and sign-reversed feedback, then stock AdamW."""
import sys

import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

from audit import TorchState
from base import R, O, panel, read, seed
from check import diff, exact


def forward(w,x,u,v):
    h = x.new_zeros((len(x),16))
    for t in x.T[:-1]:
        h = torch.relu(h@(w[R]+v).reshape(16,16).T+t[:,None]*w[:16])
    s = h@(w[R]+u).reshape(16,16).T+x[:,-1:]*w[:16]
    return torch.relu(s)@w[O].reshape(10,16).T,s.abs()@w[O].reshape(10,16).T/2


def check(i):
    state = read("start",i)["state"]
    w = torch.tensor(state[0])
    pre = read("crossPred",i)
    obs = read("crossObs",i)
    M = torch.tensor(pre["m"])
    X = torch.tensor(ndtri(qmc.Sobol(10,scramble=True,seed=panel(i,2)).random_base2(12)))
    unit = torch.tensor(np.linspace(-1.,1.,256))
    z = w[R]*0.
    for j,signs in enumerate(((1,),(1,-1),(-1,))):
        scaling = torch.tensor(pre["scale"][j])
        value = 0
        for s in signs:
            def f(d):
                return forward(w,X,d,s*d)[0]
            scores,jv = torch.func.jvp(f,(z,),(unit*scaling,))
            p = torch.softmax(scores,1)
            grad = p*(jv-(p*jv).sum(1,keepdim=True))
            value += torch.func.vjp(f,z)[1](grad)[0]/len(X)
        pred = value*scaling/pre["check"][1]/len(signs)
        print("cross JVP",i,j,diff(pred.numpy(),(M[j]@unit).numpy(),1e-9))
    live = TorchState(np.broadcast_to(state[:,None,None,None,None,R],(3,3,2,2,2,256)))
    main = TorchState(state)
    rng = torch.Generator().manual_seed(seed(i,2))
    u,v = (z.clone().requires_grad_() for _ in range(2))
    for _ in range(128):
        x = torch.randn((1024,10),generator=rng).double()
        T = torch.tensor(exact(x.numpy()))
        y = x.sort(dim=1,stable=True).indices[:,-2]
        full,absval = forward(main.w,x,u,v)
        forces = []
        for z in (absval,full):
            forces.append(torch.stack(torch.autograd.grad((z*T).mean()*10,(u,v),retain_graph=True)))
        ce = torch.nn.functional.cross_entropy(full,y)
        g = torch.autograd.grad(ce,main.w)[0]
        d = live.w.detach()-main.w[R].detach()
        feedback = torch.einsum("ptudi,pji->ptudj",d,M)
        edit = torch.stack(forces)
        live.apply(g[R]+feedback-torch.stack((edit,-edit),2))
        main.apply(g)
    _,_,second = map(torch.tensor,state)
    sides = live.w.detach()
    a,b = (.5*(sides[:,:,:,0]-sides[:,:,:,1])*torch.sqrt(torch.sqrt(second[R]/(1-.999**4096))+1e-8)).unbind(2)
    aa,bb,ab = ((left*right).sum(-1) for left,right in ((a,a),(b,b),(a,b)))
    answer = torch.stack((aa,bb,ab,ab/(aa*bb).sqrt()),-1)
    print("cross 24 arms",i,diff(answer.numpy(),obs["response"],2e-8))


if __name__=="__main__":
    for i in map(int,sys.argv[1:]):
        check(i)
