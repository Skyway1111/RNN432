"""Separate arithmetic for blind projections, norm controls, release and local deletion."""
import sys
import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc

from audit import TorchState, select
from base import AGE, D, R, O, END, read, panel, seed
from check import cpu_loss, diff, exact
from order import cubes
from predict import STOPS


def forward(w,x,pre=False):
    a,r,o = w[:16],w[R].reshape(16,16),w[O].reshape(10,16)
    h = x.new_zeros((len(x),16))
    for t in x.T:
        b = h@r.T+t[:,None]*a
        h = torch.relu(b)
    return (h@o.T,b) if pre else h@o.T


def P(v,t):
    return 1/(torch.sqrt(v/(1-.999**t))+1e-8)


def load(i):
    return torch.from_numpy(read("start",i)["state"]).unbind()


def full_mean(i,w):
    x = ndtri(qmc.Sobol(10,scramble=True,seed=panel(i,1)).random_base2(16))
    f = np.zeros((4,D))
    w = w.requires_grad_()
    for rows in np.split(x,16):
        X,T = map(torch.from_numpy,(rows,exact(rows)))
        a,r,o = w[:16],w[R].view(16,16),w[O].view(10,16)
        h = torch.zeros_like(a)
        for v in X[:,:9].T:
            h = torch.relu(h@r.T+v[:,None]*a)
        b = h@r.T
        q = b/a.abs()
        I = b*torch.erf(q/np.sqrt(2))/2+a.abs()*torch.exp(-q*q/2)/np.sqrt(2*np.pi)
        for j,h10 in enumerate((I,.5*b)):
            v = ((h10@o.T)*T).sum()/len(x)
            g,t = torch.autograd.grad(v,(w,b),retain_graph=True)
            f[2*j] += g.detach().numpy()
            f[2*j+1,R] += (t.T@h.detach()).numpy().ravel()
    ref = read("prior",i)["mean"]
    return diff(f,ref[[0,1,4,5]],1e-10)


def quadrature(i):
    w,_,v = load(i)
    pre = read("prior",i)
    x = torch.tensor(ndtri(qmc.Sobol(10,scramble=True,seed=panel(i,2)).random_base2(12)))
    d = torch.tensor(pre["mean"][1])*P(v,AGE)
    d /= d.norm()
    scores,j = torch.func.jvp(lambda u:forward(u,x),(w,),(d,))
    _,back = torch.func.vjp(lambda u:forward(u,x),w)
    p = torch.softmax(scores,dim=1)
    h = back(p*(j-(j*p).sum(1,keepdim=True)))[0]/len(x)
    k = back((j-j.mean(1,keepdim=True))/10)[0]/len(x)
    print("independent JVP",i,diff(h.numpy(),pre["H"]@d.numpy(),2e-10),
          diff(k.numpy(),pre["K"]@d.numpy(),2e-10),"I/L/last",full_mean(i,w))


def filter_check(i):
    pre = read("prior",i)
    routes = read("routes",i)
    w,m,v = read("start",i)["state"]
    p = 1/(np.sqrt(v/(1-.999**AGE))+1e-8)
    f = pre["mean"]
    u = np.zeros((4,D))
    u[0] = f[1]
    u[2] = f[1]+f[5]
    u[1,R] = f[0,R]-u[0,R]
    u[3,R] = f[0,R]+f[4,R]-u[2,R]
    m = np.zeros_like(u)
    d = np.zeros_like(u)
    errors = []
    for j in range(128):
        k = AGE+j
        m = .9*m+.1*(u-d@pre["H"].T)
        rate = .01*(k/16384)*.01**(k/2**19)
        d = (1-.001*rate)*d+rate*p*m/(1-.9**(k+1))
        if j+1 in STOPS:
            ref = routes["w"][STOPS.index(j+1)]
            errors.append(diff(d.reshape(ref.shape),ref,2e-9))
    return max(errors)


def refresh(i):
    trial = read("trial2_",i)
    z = read("repeat",i)
    joined = np.concatenate((trial["native"][-1:],trial["release"][-1].reshape(4,3,D)))
    states = [TorchState(s,AGE+256) for s in joined]
    rng = torch.Generator().manual_seed(seed(i,2))
    for k in range(640):
        x = torch.randn((1024,10),generator=rng)
        if k<256:
            continue
        x = x.double()
        y = x.sort(dim=1,stable=True).indices[:,-2]
        for s in states:
            loss = torch.nn.functional.cross_entropy(forward(s.w,x),y)
            s.apply(torch.autograd.grad(loss,s.w)[0])
        if k+1 in (384,640):
            print("release",i,k+1,diff(np.stack([s.row()[0] for s in states]),z[f"{k+1}/w"],3e-8))


def balance(i):
    state = torch.stack(load(i))
    states = state.repeat(4,1,1)
    ref = read("matched2_",i)
    length = []
    rng = torch.Generator().manual_seed(seed(i,2))
    for t in range(128):
        x = torch.randn((1024,10),generator=rng).double()
        y = x.sort(dim=1,stable=True).indices[:,-2]
        T = torch.from_numpy(exact(x.numpy()))
        k = AGE+t
        state[2] = .999*state[2]+.001*torch.from_numpy(ref["g"][t]).square()
        p = P(state[2],k+1)
        z = p[R].sqrt()
        grads,forces = [],[]
        for s,tag in zip(states,("R","R","J","J")):
            w = s[0].clone().requires_grad_()
            g,f = select(tag,w,x,y,T,p,None,None,None)
            grads.append(g)
            a = z*g[R]
            a /= a.norm()
            b = .9*z*s[1,R]+.001*(1-.9**(k+1))*s[0,R]/z
            b -= (b@a)*a
            b /= b.norm()
            v = z*f[R]
            forces.append(v-(v@a)*a-(v@b)*b)
        size = min(v.norm() for v in forces)
        length.append(size.square().item())
        lr = .01*k/16384*.01**(k/2**19)
        for j,(s,g,u) in enumerate(zip(states,grads,forces)):
            g[R] -= (-1)**j*size*u/u.norm()/z
            s[1] = .9*s[1]+.1*g
            s[0] = s[0]*(1-.001*lr)-lr*p*s[1]/(1-.9**(k+1))
    result = read("balanced",i)
    print("balance",i,diff(states[:,0].numpy(),result["end"],3e-8),
          diff(np.mean(length),result["energy"][0],3e-8))


def local(i):
    x = cubes(i)
    y = x.argsort(axis=1)[:,-2]
    w = read("trial2_",i)["states"][-1,0,:,0]
    raw = torch.stack([forward(torch.tensor(v),torch.tensor(x)) for v in w]).numpy()
    choice = raw.argmax(2)
    D = (raw[0]-raw[1]).reshape(-1,8,10)*.5
    base = (raw[0]+raw[1])*.5
    c = np.array([(-1)**(j.bit_count()) for j in range(8)])
    pairs = np.eye(8)-np.outer(c,c)/8
    seven = np.eye(8)-np.outer(c,c)
    low = pairs@D
    # Verify every marginal by summing over opposing corners.
    mismatch = max(abs((D-low)[:,j]+(D-low)[:,j^(1<<t)]).max() for j in range(8) for t in range(3))
    assert mismatch<1.e-10
    values = read("order",i)
    for k,shift in (("drop",low),("P7",seven@D)):
        b = shift.reshape(-1,10)
        pred = np.stack([(base+b).argmax(1),(base-b).argmax(1)])
        change = choice[0]!=choice[1]
        forecast = pred[0]!=pred[1]
        hit = (choice==pred).all(0)
        errors = []
        for j in (0,1):
            true = change&((choice!=y).all(0) if j else True)
            proposed = forecast&((pred!=y).all(0) if j else True)
            counts = np.array([2*(true&hit).sum(),true.sum()+proposed.sum()])/len(y)
            errors.append(diff(counts,values[f"local/{k}/count"][:2,j]))
        print("local",i,k,mismatch,max(errors))


if __name__=="__main__":
    mode = sys.argv[1]
    ids = list(map(int,sys.argv[2:]))
    if mode=="all":
        print("independent raw-coordinate response",len(ids),max(map(filter_check,ids)))
    else:
        for i in ids:
            for fn in {"prior":(quadrature,),"extra":(balance,refresh,local),"both":(quadrature,balance,refresh,local)}[mode]:
                fn(i)
