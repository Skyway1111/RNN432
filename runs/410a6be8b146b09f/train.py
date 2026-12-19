"""CPU training. Capital G/S/M/H send P to Wi and Wo, vary only Wh supervision."""
from copy import deepcopy
import time

import numpy as np
import torch
import torch.nn.functional as nn

from az import zoo
import signs

GRID = (0, 32, 128, 256, 512, 768, 1024, 1280, 1536, 1792, 2048, 2560, 3072,
        3584, 4096, 5120, 6144, 7168, 8192, 10240, 12288, 14336, 16384)
EDIT = ('H-', 'G+', 'G-', 'S+', 'S-', 'M+', 'M-')
BASE = tuple('PQLDNZUV')
REPEAT = ('Pr', 'Qr')
B = 1024


def rng(seed):
    return torch.Generator().manual_seed(seed)


def shuffle(mask, live, p, q, random, n):
    """Exact F count per receiver, gate activity, and ordered pair of labels."""
    key = ((2*(n*p+q))[:, None]+live).T
    src = torch.argsort(random.T)
    src = src.gather(1, key.gather(1, src).argsort(dim=1, stable=True))
    dst = key.argsort(dim=1, stable=True)
    return torch.empty_like(mask.T).scatter_(1, dst, mask.T.gather(1, src)).T


def route(net, x, h, y, arm, random, sign):
    s = arm[0]
    if s == 'H':
        return torch.full_like(h[:, -1], arm[-1]=='+', dtype=torch.bool)
    a, r, o = net.parameters()
    f = (h[:, -2] @ r.T).abs() < (x[:, -1, None] * a.T).abs()
    if s == 'S':
        f = shuffle(f, h[:, -1] > 0, y['P'], y['Q'], random, x.shape[1])
    if s == 'M' and not sign:
        f = ~f
    return f if arm[-1] == '+' else ~f


def mixed(state, x, y, arm, random, sign, inspect=False):
    net, opt, schedule = state
    if opt is not None:
        opt.zero_grad(set_to_none=True)
    a, r, o = net.parameters()
    h, _ = net[0](x[..., None])
    last = h[:, -1]
    z = net[1](last)
    dp, dq = [torch.autograd.grad(nn.cross_entropy(z, y[k]), z)[0] for k in 'PQ']
    with torch.no_grad():
        via_p = route(net, x, h, y, arm, random, sign)
        adj_p, adj_q = dp @ o, dq @ o
        adj = torch.where(via_p, adj_p, adj_q)
        o.grad = dp.T @ last
    r.grad, = torch.autograd.grad(last, r, adj, retain_graph=True)
    a.grad, = torch.autograd.grad(last, a, adj_p)
    if inspect:
        return via_p, h.detach(), (adj_p-adj_q).detach()
    if opt is not None:
        opt.step()
        schedule.step()


class PackedAdamW:
    """Same CPU FP32 scalar AdamW operations, one tensor for all active trajectories."""
    def __init__(self, states, d):
        self.params = [tuple(net.parameters()) for net,_,_ in states.values()]
        self.w = torch.stack([torch.nn.utils.parameters_to_vector(q).detach() for q in self.params])
        for row,params in zip(self.w,self.params):
            torch.nn.utils.vector_to_parameters(row,params)
        self.mean = torch.zeros_like(self.w)
        self.var = torch.zeros_like(self.w)
        self.peak = .04/np.sqrt(d)

    def step(self, n, t):
        w,m,v = self.w[:n],self.mean[:n],self.var[:n]
        ps = [p for row in self.params[:n] for p in row]
        g = torch.cat([p.grad.ravel() for p in ps]).view_as(w)
        for p in ps:
            p.grad = None
        lr = self.peak*(min(1.,t/16384)*max(.01,.01**(2*t/2**20)))
        w.mul_(1-lr*.001)
        m.lerp_(g,1-.9)
        v.mul_(.999).addcmul_(g,g,value=1-.999)
        denom = (v.sqrt()/(1-.999**(t+1))**.5).add_(1e-8)
        w.addcdiv_(m,denom,value=-lr/(1-.9**(t+1)))


def run(seed, size, horizons, end=None, verbose=False, packed=False, peak=None):
    start = time.process_time()
    d, n = size
    net = zoo.initialize(seed, size)
    if packed:
        order = sorted(horizons,key=horizons.get,reverse=True)
        states = {k:(deepcopy(net),None,None) for k in order}
        opt = PackedAdamW(states,d)
        if peak is not None:
            opt.peak = peak
    else:
        states = {k: zoo.training(deepcopy(net)) for k in horizons}
    data, coin, repeat, random, sign = (rng(seed+i*1000000) for i in range(1, 6))
    end = end or max(horizons.values())
    save = {k: [zoo.flat(net)] for k in states}
    check = set(GRID)
    for t in range(1, end+1):
        x = torch.randn(B, n, generator=data)
        toss = (torch.rand(B, generator=coin) < .5) if 'U' in states else None
        y = signs.batch(x, toss)
        if 'Pr' in states:
            xr = torch.randn(B, n, generator=repeat)
            yr = signs.batch(xr)
        if 'G+' in states:
            randoms = torch.rand(B, d, generator=random)
            orientation = torch.rand((), generator=sign).item() < .5
        for arm, state in states.items():
            if arm in EDIT:
                mixed(state, x, y, arm, randoms, orientation)
            else:
                inputs,targets = (xr,yr[arm[0]]) if arm in REPEAT else (x,y[arm])
                if packed:
                    net = state[0]
                    _,h = net[0](inputs[...,None])
                    nn.cross_entropy(net[1](h[0]),targets).backward()
                else:
                    zoo.update(state, inputs, targets)
        if packed:
            opt.step(len(states),t-1)
        if t in check:
            for arm,state in states.items():
                save[arm].append(zoo.flat(state[0]))
            if verbose:
                print('timing', seed, size, t, len(states), round(time.process_time()-start, 3),
                      flush=True)
            states = {k: v for k, v in states.items() if horizons[k] > t}
    arrays = {k: np.asarray(v, dtype=np.float32) for k, v in save.items()}
    for k, v in arrays.items():
        assert len(v) == sum(t <= min(end, horizons[k]) for t in GRID)
        assert np.isfinite(v).all()
    return arrays
