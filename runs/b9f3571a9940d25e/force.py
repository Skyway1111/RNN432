"""Two independent signed integration designs for ordinary initial weights."""
from hashlib import sha256
from itertools import permutations
from pathlib import Path
import sys
import time

import numpy as np
from scipy.special import ndtri, softmax
import torch as th

from az.field import unpack, terms
from az.zoo import flat, initialize
from checks import labels
from core import CACHE, CELLS, FIRST, setup


def orbit(n, seed, count):
    """Stratify A,B,C positions, where A is farthest from the top-three conditional midpoint."""
    rng = np.random.default_rng(seed)
    perms = np.array(list(permutations(range(n), 3)))
    assert count % len(perms) == 0
    a,b,c = np.tile(perms,(count//len(perms),1)).T
    r = np.arange(count)
    u = rng.random((count,n))
    v = 0 if n == 3 else np.sort(u, axis=1)[:, -4]
    center, radius = (1+v)/2, (1-v)/2
    absdev = np.sort(rng.random((count,3)), axis=1)[:,::-1]
    mag = absdev.T*radius
    # Values below the top three given the fourth order statistic.
    if n > 3:
        lower = np.ones_like(u, dtype=bool)
        lower[r,a] = lower[r,b] = lower[r,c] = False
        rest = np.where(lower)[1].reshape(count,n-3)
        fourth = rest[r,rng.integers(n-3, size=count)]
        u = rng.random((count,n))*v[:,None]
        u[r,fourth] = v
    u[r,c] = center + rng.choice([-1,1],count)*mag[2]
    e = np.eye(n)
    d = (e[b]+e[c])*.5-1/n
    t = (e[b]-e[c])*.5
    xs, qs = [], []
    for sa,sb in ((1,1),(1,-1),(-1,1),(-1,-1)):
        u[r,a],u[r,b] = center+sa*mag[0],center+sb*mag[1]
        x = ndtri(u)
        delta = t*sa*sb
        native, wrong = labels(x)
        np.testing.assert_allclose(d+delta, e[native]-1/n, rtol=0, atol=1e-14)
        np.testing.assert_allclose(d-delta, e[wrong]-1/n, rtol=0, atol=1e-14)
        odd = -sa*d if n == 3 else terms(n)[2]*(x-x.mean(1,keepdims=True))
        xs.append(x)
        qs.append(np.stack((d,delta,odd)))
    return np.concatenate(xs), np.concatenate(qs, axis=1)


def forward(weights, x):
    wi, wh, wo = weights
    h = [np.zeros((len(x),len(wi)))]
    for v in x.T:
        h.append(np.maximum(h[-1] @ wh.T + v[:,None]*wi, 0))
    return h, h[-1] @ wo.T


def back(weights, x, h, target):
    _, wh, wo = weights
    go = target.transpose(0,2,1) @ h[-1]
    g = target @ wo
    gi, gr = 0., 0.
    for j in reversed(range(x.shape[1])):
        g *= (h[j+1]>0)
        gt = g.transpose(0,2,1)
        gi = gi + (gt @ x[:,j])
        if j:
            gr = gr + gt @ h[j]
            g = g @ wh
    return np.concatenate([gi,gr.reshape(len(target),-1),go.reshape(len(target),-1)],1)


def gradient(weights, x, q):
    h, z = forward(weights,x)
    p = softmax(z,axis=1)
    return back(weights,x,h,np.concatenate([q,(p-1/p.shape[1])[None]]))


def integrate(w, panel):
    x, q = panel
    plus, minus = 0.,0.
    for j in range(0,len(x),1024):
        sl = slice(j,j+1024)
        a = gradient(w, x[sl], q[:,sl])
        b = gradient(w,-x[sl], q[:,sl])
        plus += a
        minus += b
    even = (plus+minus)/(2*len(x))
    odd = (plus-minus)/(2*len(x))
    # D_E, T_E, D_H, T_H, model P, new odd shared O, removed linear F.
    dh, thard = even[:2] if x.shape[1]==3 else (plus/len(x))[:2]
    o,f = (odd[2], np.zeros_like(dh)) if x.shape[1]==3 else (.6**.5*odd[0],odd[2])
    return np.stack([*even[:2], dh, thard, even[3], o, f])


def crosscheck():
    worst = 0.
    for d,n in CELLS:
        net = initialize(0,(d,n)).double()
        w = unpack(flat(net),d,n)
        x,q = orbit(n,947499,720)
        g = integrate(w,(x,q))
        xx = np.concatenate((x,-x))
        y, z = labels(xx)
        ey, ez = np.eye(n)[y], np.eye(n)[z]
        midpoint = (ey+ez)*.5-1/n
        delta = (ey-ez)*.5
        if n==3:
            o = -np.sign(xx[np.arange(len(xx)), np.argmax(abs(xx),axis=1)])[:,None]*midpoint
            lin = np.zeros_like(o)
        else:
            o = .6**.5*np.concatenate([midpoint[:len(x)],-midpoint[:len(x)]])
            lin = terms(n)[2]*(xx-xx.mean(1,keepdims=True))
        out = net[1](net[0](th.from_numpy(xx[...,None]))[0][:,-1])
        p = out.detach().softmax(1).numpy()
        targets = [np.tile(a[:len(x)],(2,1)) for a in (midpoint,delta)]
        targets.extend([a if n==3 else np.concatenate([2*a[:len(x)],np.zeros_like(a[:len(x)])])
                        for a in (midpoint,delta)])
        targets.extend([p-1/n,o,lin])
        for i,t in enumerate(targets):
            gg = th.autograd.grad(out, list(net.parameters()), th.from_numpy(t)/len(xx), retain_graph=True)
            ref = th.cat([a.flatten() for a in gg]).numpy()
            worst = max(worst,np.abs(g[i]-ref).max())
        print('independent signed orbit vs autograd',d,n,worst)
        assert worst < 2e-14
    print('archive panel timing next')


def generate(start, stop, count, dest, pilot=False):
    for n in (3,10):
        panels = [orbit(n,j+n,count) for j in (947500,947600)]
        for d in (4,16):
            clock = time.process_time()
            w0 = np.stack([flat(initialize(seed,(d,n))) for seed in range(start,stop)])
            g = np.stack([[integrate(unpack(p,d,n), panel) for panel in panels] for p in w0])
            assert np.isfinite(g).all()
            if not pilot:
                np.savez_compressed(dest/f'force{d}_{n}.npz', g=g, w0=w0, count=count)
            print('force',d,n,count,g.shape,sha256(g.tobytes()+w0.tobytes()).hexdigest(),
                  'cpu_s',round(time.process_time()-clock,3),flush=True)


if __name__ == '__main__':
    setup()
    if sys.argv[1] == 'check':
        crosscheck()
        generate(0,2,int(sys.argv[2]),CACHE,True)
    else:
        generate(FIRST,FIRST+int(sys.argv[1]),int(sys.argv[2]),Path(sys.argv[3]))
