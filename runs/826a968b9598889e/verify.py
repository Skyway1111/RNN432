"""Independent arithmetic. Autograd, stock AdamW and a separate interval integrator."""
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import ndtr, ndtri
from scipy.stats import qmc

from base import AGE, CUT, T, log, panel, read, seed
from flow import Point
from surface import final, inject
from tangent import boundary, coefficients, tangent

torch.set_num_threads(1)


def net(w, x, masks=None, history=False):
    a, r, o = w.split((16,256,160))
    r = r.view(16,16)
    h = w.new_zeros((len(x),16))
    active = []
    for k, token in enumerate(x.T):
        u = F.linear(h,r)+torch.outer(token,a)
        active.append(u.detach()>0)
        if masks is not None and k<len(masks):
            h = u.relu().detach()+masks[k]*(u-u.detach())
        else:
            h = u.relu()
    z = F.linear(h,o.view(10,16))
    return (z,active,h) if history else z


def targets(x):
    top, order = x.double().sort(stable=True,descending=True)
    tails = torch.erfc(top[:,:4]/np.sqrt(2.))
    hi = tails[:,0]+tails[:,2]>tails[:,3]
    return torch.where(hi,order[:,0],order[:,2]), order[:,1]


def qmc_x(i, j, power):
    design = qmc.Sobol(d=10, seed=panel(i,j)).random_base2(power)
    return torch.from_numpy(ndtri(design))


def agreement(name, actual, reference, tolerance=2e-10):
    err = np.max(abs(np.asarray(actual)-np.asarray(reference)))
    if err>tolerance:
        raise AssertionError((name,err))
    return err


def differentiate(w, x, label):
    return torch.autograd.grad(F.cross_entropy(net(w,x),label),w)[0]


def replay(i, mode="real"):
    """Recompute both native and crossed optimizer paths. Compare FP32 as sensitivity."""
    cut = read("cut",i)
    experiment = read("pred" if mode=="qmc" else "trial",i)
    dtype = torch.float32 if mode=="FP32" else torch.float64
    starts = [cut[k] for k in ("A","B","B")]*2
    param = [torch.tensor(v[0],dtype=dtype,requires_grad=True) for v in starts]
    opt = torch.optim.AdamW(param, weight_decay=.001, foreach=False)
    for w,st in zip(param,starts):
        opt.state[w] = dict(step=torch.tensor(float(CUT)),exp_avg=torch.tensor(st[1],dtype=dtype),
                            exp_avg_sq=torch.tensor(st[2],dtype=dtype))
    stream = torch.Generator().manual_seed(seed(i,2))
    worst = 0.
    for t in range(T if mode!="real" else 64):
        x = (qmc_x(i,100+t,13) if mode=="qmc"
             else torch.randn(1024,10,generator=stream).to(dtype))
        target = targets(x)
        for u in (0,1):
            a,b,c = param[3*u:3*u+3]
            a.grad = differentiate(a,x,target[u])
            for v,w in enumerate((b,c)):
                key = v if t<T else u
                w.grad = differentiate(w,x,target[key])
                if key!=u:
                    w.grad += a.grad-differentiate(a,x,target[key])
        k = CUT+t
        opt.param_groups[0]["lr"] = .01*(k/16384)*.01**(k/524288)
        opt.step()
        weights = torch.stack(param).detach().double().numpy().reshape(2,3,-1)
        worst = max(worst, np.max(abs(weights-experiment["w"][:,:,t+1])))
    moment = "not scored"
    if mode!="FP32":
        current = np.stack([[opt.state[w][k].numpy() for k in ("exp_avg","exp_avg_sq")]
                            for w in param]).reshape(2,3,2,-1)
        moment = agreement("moments",current,experiment["last"],5e-10)
        if worst>5e-10:
            raise AssertionError(("AdamW",i,mode,worst))
    log("independent AdamW", i, mode, "max weights", worst, "moments", moment)
    return worst, weights


def derivatives(i):
    cut = read("cut",i)
    pred = read("pred",i)
    ana = read("tangent",i)
    a = torch.tensor(cut["A"][0],requires_grad=True)
    b = torch.tensor(cut["B"][0],requires_grad=True)
    d = (b-a).detach()
    x = qmc_x(i,4,14)
    y = targets(x)
    f = [(differentiate(b,x,t)-differentiate(a,x,t)).numpy() for t in y]
    err = [agreement("secants",f,pred["f"])]
    x = qmc_x(i,3,13)
    p = net(a,x).softmax(1).detach()
    grad = torch.autograd.grad(F.cross_entropy(net(a,x),p),a,create_graph=True)[0]
    hy = torch.autograd.grad(grad @ d,a)[0].numpy()
    if pred["top"][0]*max(.01*t/16384*.01**(t/524288) for t in range(CUT,CUT+T)) < 36.:
        err.append(agreement("ggn",hy,pred["h"] @ d.numpy()))
    x = qmc_x(i,6,13)
    for l,t in enumerate(targets(x)):
        z = net(a,x)
        adj = z.detach().softmax(1)-F.one_hot(t,10)
        g = torch.autograd.grad((z*adj).sum()/len(x),a,create_graph=True)[0]
        value = torch.autograd.grad(g @ d,a)[0].numpy()
        err.append(agreement("smooth",value,ana["smooth"][l]))
    # Native torch masks at B and surgical masks copied from A.
    x = x[:512]
    z, n = targets(x)
    label = (F.one_hot(z,10)-F.one_hot(n,10)).double()
    aa = net(a,x,history=True)[1]
    b0 = net(b,x)
    b1 = net(b,x,aa)
    jump = torch.autograd.grad(((b0-b1)*label).sum()/len(x),b)[0].numpy()
    u,v = (Point(cut[k][0],x.numpy()) for k in ("A","B"))
    err.append(agreement("gate telescope",inject(u,v,label.numpy(),np.ones((10,16))),jump))
    # A terminal gate difference is exactly the effect of changing just its last mask.
    j = int(read("sites",i)["j"])
    mixed = list(aa)
    mixed[-1] = mixed[-1].clone()
    mixed[-1][:,j] = net(b,x,history=True)[1][-1][:,j]
    one = torch.autograd.grad(((net(b,x,mixed)-net(b,x,aa))*label).sum()/len(x),b)[0]
    mask = np.zeros((10,16))
    mask[9,j] = 1
    err.append(agreement("terminal site",inject(u,v,label.numpy(),mask),one.numpy()))
    log("independent f, GGN, smooth, masks",i,"max",max(err))
    return max(err)


def intervals(i):
    """Exact quadrature using one conditional mean per slab. Re-sort all ten values."""
    cut = read("cut",i)
    a = torch.tensor(cut["A"][0])
    b = torch.tensor(cut["B"][0],requires_grad=True)
    x = qmc_x(i,5,6)
    endpoints = []
    for w in (a,b):
        _,_,h = net(w,x[:,:9],history=True)
        bias = F.linear(h,w[16:272].view(16,16))
        endpoints.append(ndtr((-bias/w[:16]).detach().numpy()))
    pre = ndtr(x[:,:9].numpy())
    m,s,t = np.sort(pre,axis=1)[:,-3:][:,::-1].T
    ends = np.clip(np.column_stack([np.zeros(len(x)),np.ones(len(x)),pre,*endpoints,
                                   1-s+t,1-m+t,m+t-1]),0,1)
    ends.sort(axis=1)
    r,c = np.nonzero(np.diff(ends)>1e-14)
    lo,hi = ends[r,c],ends[r,c+1]
    prob = hi-lo
    normal = lambda z: np.exp(-.5*ndtri(z)**2)/np.sqrt(2*np.pi)
    value = (normal(lo)-normal(hi))/prob
    mid = ndtri(.5*(lo+hi))
    value = np.where((ndtr(value)<=lo)|(ndtr(value)>=hi),mid,value)
    grid = x[r].clone()
    grid[:,9] = torch.from_numpy(value)
    z,n = targets(grid)
    label = (F.one_hot(z,10)-F.one_hot(n,10))*torch.from_numpy(prob)[:,None]
    mask = net(a,grid,history=True)[1]
    diff = net(b,grid,mask[:-1])-net(b,grid,mask)
    expected = torch.autograd.grad((label*diff).sum()/len(x),b)[0].numpy()
    A,B = (Point(cut[k][0],x.numpy()) for k in ("A","B"))
    err = agreement("conditional",final(A,B),expected)
    # Analytic moving-boundary derivative versus the exact integrated finite contrast.
    y = cut["B"][0]-cut["A"][0]
    local = boundary(A,y,tangent(A,y),coefficients(A,9))
    eps = 1e-6
    left,right = [final(A,Point(cut["A"][0]+sg*eps*y,x.numpy())) for sg in (-1,1)]
    derivative = agreement("signed last Hessian",(right-left)/(2*eps),local[1]-local[0],5e-7)
    log("conditional slabs",i,len(prob),"max force",err,"boundary",derivative)
    return err,derivative


def geometry(i):
    """Select O again by independent gradient and autograd Hessian-vector products."""
    from az import teachers
    root = read("fork",i)["root"]
    mask = read("mask",i)
    a = torch.tensor(root[0].astype(float),requires_grad=True)
    s = 1/(np.sqrt(root[2].astype(float)/(1-.999**AGE))+1e-8)
    force = torch.zeros_like(a)
    for j in range(2):
        x,_ = teachers.quartet(np.random.default_rng(panel(i,j)).standard_normal((16384,10)))
        for sample in torch.from_numpy(x).split(4096):
            z,n = targets(sample)
            force += (differentiate(a,sample,z)-differentiate(a,sample,n))/32
    agreement("contrast",force.numpy(),mask["contrast"].mean(0))
    if mask["mode"]>36:
        log("selection spectral cap, gradient only",i)
        return
    x = qmc_x(i,2,13)
    p = net(a,x).softmax(1).detach()
    g = torch.autograd.grad(F.cross_entropy(net(a,x),p),a,create_graph=True)[0]
    d = torch.zeros_like(a)
    m = torch.zeros_like(a)
    for t in range(AGE,CUT):
        eta = .01*(t/16384)*.01**(t/524288)
        m = .9*m+.1*(force+torch.autograd.grad(d @ g,a,retain_graph=True)[0])
        d = d-eta*(torch.from_numpy(s)*m+.001*d)
    idx = (d*force)[16:272].topk(16).indices+16
    np.testing.assert_array_equal(idx.numpy(),mask["O"])
    log("independent selection",i,agreement("displacement",d.numpy(),mask["delta"]))


if __name__=="__main__":
    for v in sys.argv[1:]:
        i=int(v)
        geometry(i)
        derivatives(i)
        intervals(i)
        for mode in ("real","FP32","qmc"):
            replay(i,mode)
