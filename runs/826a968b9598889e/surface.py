"""Signed, per-use changes in the gradient of logit_Z - logit_N."""
import numpy as np
from scipy.special import ndtr, ndtri

from az import field
from base import CUT, panel
from flow import Point, design, inverse


def sites(a, b, label, direction):
    """Telescope backward masks. Later masks B, earlier masks A, weights and states B."""
    x = a.x
    da, dr, _ = field.unpack(direction,16,10)
    _, r, o = b.model
    delta = np.zeros_like(a.h[0])
    back = label @ o
    contrib = np.empty_like(a.h[1:])
    for t in range(10):
        dv = delta @ r.T+b.h[t] @ dr.T+x[:,t:t+1]*da
        contrib[t] = dv*(b.open[t].astype(float)-a.open[t])
        delta = dv*a.open[t]
    for t in range(9,-1,-1):
        contrib[t] *= back
        if t:
            back = (back*b.open[t]) @ r
    np.testing.assert_allclose(contrib.sum()/len(x), direction @ (b.back(label)-b.back(label, a.open)), atol=1e-10)
    return contrib.mean(1), np.mean(np.abs(contrib),1), np.mean(a.open!=b.open,1)


def sector(x):
    """CDF intervals for the final draw. Z,N constant within each open interval."""
    rank = np.argsort(x[:, :9], kind="stable")[:, -4:][:, ::-1]
    m, s, t, v = ndtr(np.take_along_axis(x, rank, axis=1)).T
    mc, sc, tc, _ = rank.T
    end = np.full_like(mc, 9)
    bounds = np.column_stack([np.zeros_like(m), v, np.clip(m+t-1,v,t), t, np.clip(1-m+t,t,s),
                              s, m, np.clip(1-s+t,m,1), np.ones_like(m)])
    z = np.column_stack([np.where(1-m>t-v,mc,tc), tc,mc,mc,end,np.where(1-m>s-t,mc,sc),end,sc])
    n = np.column_stack([sc,sc,sc,sc,sc,end,mc,mc])
    return bounds,z,n


def root(point):
    a, r, _ = point.model
    offset = point.h[9] @ r.T
    x = np.divide(-offset, a, where=a!=0, out=np.where(offset>0, -np.inf, np.inf))
    return ndtr(x), np.exp(-.5*x*x)/np.sqrt(2*np.pi), a>=0


def moments(root, lo, hi, pl, ph):
    """Integral of (1,x) against the standard Gaussian within this open region."""
    u, phi, positive = root
    cap = np.clip(u,lo,hi)
    pc = np.where(u<lo, pl, np.where(u>hi, ph, phi))
    return np.where(positive, hi-cap, cap-lo), np.where(positive, pc-ph, pl-pc)


def final(a, b, direction=None):
    """Condition on the first nine draws. Integrate over draw ten before averaging."""
    x = a.x
    bounds, z, n = sector(x)
    phi = np.exp(-.5*ndtri(bounds)**2)/np.sqrt(2*np.pi)
    ra, rb = root(a), root(b)
    _, r, o = b.model
    mass = np.zeros_like(a.h[0])
    weighted = mass.copy()
    parts = []
    if direction is not None:
        da, dr, _ = field.unpack(direction,16,10)
        delta = np.zeros_like(mass)
        for t in range(9):
            delta = (delta @ r.T+b.h[t] @ dr.T+x[:,t:t+1]*da)*a.open[t]
        bias = delta @ r.T+b.h[9] @ dr.T
        count = np.zeros_like(mass)
        blind = np.zeros_like(mass)
    for j in range(8):
        rng = (bounds[:,j:j+1], bounds[:,j+1:j+2], phi[:,j:j+1], phi[:,j+1:j+2])
        wa, xa = moments(ra, *rng)
        wb, xb = moments(rb, *rng)
        adj = o[z[:,j]]-o[n[:,j]]
        prob, first = (wb-wa)*adj, (xb-xa)*adj
        mass += prob
        weighted += first
        if direction is not None:
            parts.append((bias*prob+da*first).mean(0))
            count += np.where(ra[2]==rb[2], np.abs(wb-wa), rng[1]-rng[0]-np.abs(wb+wa-rng[1]+rng[0]))
            blind += np.abs(bias*(wb-wa)+da*(xb-xa))
    grad = descend(a,b,mass,weighted)
    if direction is None:
        return grad
    parts = np.stack(parts)
    np.testing.assert_allclose(grad @ direction, parts.sum(), atol=1e-10)
    return grad, parts, count.mean(0), blind.mean(0)*np.std(o,axis=0)


def descend(a,b,mass,weighted):
    """Backpropagate the integrated last-use preactivation adjoint."""
    _, r, _ = b.model
    da = weighted.sum(0)
    dr = mass.T @ b.h[9]
    back = mass
    for t in range(8,-1,-1):
        back = (back @ r)*a.open[t]
        da += b.x[:, t] @ back
        dr += back.T @ b.h[t]
    return np.concatenate([da,dr.ravel(),np.zeros(160)])/len(mass)


def inject(a, b, label, chosen, rows=None):
    """Return a subset of the exact telescoping identity. No forward changes."""
    _, r, o = b.model
    back = label @ o
    prop = np.zeros_like(back)
    da, dr = np.zeros(16), np.zeros_like(r)
    for t in range(9,-1,-1):
        change = b.open[t].astype(float)-a.open[t]
        direct = back*change*chosen[t]
        if rows is not None:
            direct *= rows[:,None]
        actual = prop*a.open[t]+direct
        da += b.x[:,t] @ actual
        if t:
            dr += actual.T @ b.h[t]
            prop = actual @ r
            back = (back*b.open[t]) @ r
    return np.concatenate([da, dr.ravel(), np.zeros(160)])/len(back)


def select(i, cut, pred):
    x,y = design(panel(i, 5), 13)
    a,b = (Point(cut[k][0], x) for k in ("A","B"))
    hy = pred["h"] @ (cut["B"][0]-cut["A"][0])
    direction = inverse(cut["A"][2], CUT)*hy
    direction /= hy @ direction
    g, part, count, blind = final(a,b,direction)
    signed, absolute, sample = sites(a,b,y[0]-y[1],direction)
    j = abs(part.sum(0)).argmax()
    return dict(q=g,part=part,count=count,blind=blind,site=signed,absolute=absolute,sample=sample,j=j)
