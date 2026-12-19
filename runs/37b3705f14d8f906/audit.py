"""Independent PyTorch continuations, smooth finite differences and ordered counts."""
import sys

import numpy as np
import torch

from base import AGE, A, R, O, DEN, END, normal, read, seed
from check import cpu_loss, diff, exact
from predict import NAMES, STOPS
from score import COUNT
from trial import ARMS


class TorchState:
    def __init__(self,state,age=AGE,dtype=torch.float64):
        self.age = age
        self.w = torch.tensor(state[0],dtype=dtype,requires_grad=True)
        self.opt = torch.optim.AdamW([self.w],lr=.01,weight_decay=.001)
        self.opt.state[self.w].update(step=torch.tensor(float(age)),
                  exp_avg=torch.tensor(state[1],dtype=dtype),exp_avg_sq=torch.tensor(state[2],dtype=dtype))

    def row(self):
        a = self.opt.state[self.w]
        return torch.stack([self.w.detach(),a["exp_avg"],a["exp_avg_sq"]]).double().numpy()

    def apply(self,grad):
        t = self.age
        self.opt.param_groups[0]["lr"] = .01*min(1,t/16384)*max(.01,.01**(2*t/2**20))
        self.w.grad = grad
        self.opt.step()
        self.age += 1


def gates(w,x):
    a,r = w[:16],w[R].view(16,16)
    h = torch.zeros_like(a)
    m = []
    for v in x.T:
        h = torch.relu(h@r.T+v[:,None]*a)
        m.append((h>0).to(x.dtype))
    return m


def fields(w,x,y,T,tag,ref=None):
    mode = tag if tag in ("I","E","B","K","T","L") else "V"
    if tag=="tangent":
        a,r,o = w[:16],w[R].view(16,16),w[O].view(10,16)
        h = torch.zeros_like(a)
        for j,v in enumerate(x.T):
            s = h@r.T+v[:,None]*a
            h = s*ref[j]
        loss = torch.nn.functional.cross_entropy(h@o.T,y)
        aux = ((s*(ref[-1]-.5)@o.T)*T).sum()/len(x)
    else:
        if tag in ("M10","M9"):
            cut = 9 if tag=="M10" else 8
            ref = gates(w.detach(),x)[:cut]+ref[cut:]
        if tag not in ("M","M10","M9"):
            ref = None
        loss,aux = cpu_loss(w,x,y,T,mode,ref)
    g = torch.autograd.grad(loss,w,retain_graph=True)[0]
    f = torch.autograd.grad(aux,w)[0]
    return g,f


def select(tag,w,x,y,T,p,ref,f0,mean):
    g,f = fields(w,x,y,T,"T" if tag in ("TF","TH") else tag,ref)
    if tag in ("A","R","O"):
        k = {"A":A,"R":R,"O":O}[tag]
        out = torch.zeros_like(g)
        out[k] = f[k]
        f = out
    if tag in ("F","H9","J","Jn","TF","TH"):
        a,r,o = w[:16],w[R].view(16,16),w[O].view(10,16)
        h = torch.zeros_like(a)
        for v in x[:,:9].T:
            h = torch.relu(h@r.T+v[:,None]*a)
        extra = r.detach().clone().requires_grad_(True)
        b = h@extra.T+x[:,9:]*a
        z = torch.relu(b) if tag[0]=="T" else b.abs()/2
        last = torch.autograd.grad(((z@o.T)*T).sum()/len(x),extra)[0].flatten()
        old = f[R]-last
        out = torch.zeros_like(g)
        if tag[0]=="J":
            d = last-old
            if tag=="Jn":
                d *= torch.linalg.norm(p[R].sqrt()*f[R])/torch.linalg.norm(p[R].sqrt()*d)
            out[R] = d
        else:
            out[R] = last if tag in ("F","TF") else old
        f = out
    if tag=="X":
        f = f0
    if tag=="U":
        f = mean
    if tag in ("Q","S"):
        proj = g*torch.dot(p*g,f)/torch.dot(p*g,g)
        f = proj if tag=="S" else f-proj
    return g,f


def series(i,full):
    state = read("start",i)["state"]
    main = TorchState(state)
    pred = read("matched2_",i)
    obs = read("trial2_",i)
    tags = ARMS if full else ("V","M","R","F","H9","S","Jn")
    live = {(k,j):TorchState(state) for k in (*tags,"tangent") for j in (0,1)}
    mean = torch.tensor(read("prior",i)["mean"][0])
    p = 1/(torch.sqrt(torch.tensor(state[2])/(1-.999**AGE))+1e-8)
    rng = torch.Generator().manual_seed(seed(i,2))
    coin = np.random.default_rng(seed(i,4)).permutation(np.tile([1.,-1.],END//2))
    discrepancies = []
    eps = 1e-4
    for t in range(END):
        x = torch.randn((1024,10),generator=rng).double()
        y = x.sort(dim=1,stable=True).indices[:,-2]
        T = torch.from_numpy(exact(x.numpy()))
        ref = gates(main.w.detach(),x)
        g,f = fields(main.w,x,y,T,"V")
        discrepancies.append(diff(pred["g"][t],g.numpy(),2e-9))
        discrepancies.append(diff(pred["f"][t],f.numpy(),2e-9))
        for (tag,j),model in live.items():
            b,c = select(tag,model.w,x,y,T,p,ref,f,mean)
            dose = {0:1.,1:-1.}[j]
            scale = coin[t] if tag=="C" else eps if tag=="tangent" else 1.
            model.apply(b-dose*scale*c)
        main.apply(g)
        if t+1 in STOPS:
            h = STOPS.index(t+1)
            err = diff(main.row(),pred["w"][h],2e-9)
            dev = []
            for (k,j),model in live.items():
                if k!="tangent":
                    dev.append(diff(model.row(),obs["states"][h,ARMS.index(k),j],2e-9))
            tangent = (live["tangent",0].row()[0]-live["tangent",1].row()[0])/(2*eps)
            d = pred["d"][h,NAMES.index("smooth")]
            print("torch",i,t+1,len(dev),"N",err,"branches",max(dev),"FD",diff(tangent,d,2e-7))
    print("max ordinary gradient discrepancy",max(discrepancies))


def choices(i):
    x = torch.from_numpy(normal(seed(i,5),COUNT))
    target = x.sort(dim=1,stable=True).indices[:,-2].numpy()
    T = exact(x.numpy())
    g = read("matched2_",i)
    z = read("trial2_",i)
    result = read("score2_",i)
    def run(w):
        a,r,o = torch.tensor(w[:16]),torch.tensor(w[R]).reshape(16,16),torch.tensor(w[O]).reshape(10,16)
        h = torch.zeros_like(a)
        for v in x.T:
            h = torch.relu(h@r.T+v[:,None]*a)
        c = h@o.T
        return c.numpy(),c.argmax(1).numpy()
    errors = []
    for t in (16,128):
        k = STOPS.index(t)
        truth = np.stack([run(v)[1] for v in z["states"][k,0,:,0]])
        for j,method in enumerate(NAMES):
            d = g["d"][k,j]
            w = g["w"][k,0]
            (b,p),(c,m) = run(w+d),run(w-d)
            a,l = truth
            event = (a!=l)
            changed = (p!=m)
            correct = (a==p)&(l==m)
            orient = np.sign((b-c)[np.arange(COUNT),a]-(b-c)[np.arange(COUNT),l])
            for col,(real,guess) in enumerate(((event,changed),
                    (event&(a!=target)&(l!=target),changed&(p!=target)&(m!=target)))):
                count = np.array([2*np.sum(real&correct),np.sum(real)+np.sum(guess),
                          np.sum((1+orient[real])/2),real.sum(),guess.sum()])/COUNT
                ref = result[f"{t}/forecast/{method}/count"][:,col]
                errors.append(diff(count,ref,2e-12))
    print("recount",i,len(errors),"max",max(errors),"energy",diff(np.sum(T*T)/len(T),result["Tenergy"]))


if __name__=="__main__":
    for a in sys.argv[1:]:
        i = int(a)
        choices(i)
        series(i,i in (0,-13))
