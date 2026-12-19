"""Score features. Only the fitting loss uses a common positive scale per row."""
from itertools import combinations
import numpy as np

I, J = np.array(list(combinations(range(10), 2))).T
KNOTS = np.array([-.25, -.12, -.065, -.025, 0., .04, .085, .18])
HINGES = (.2, .45, .7, .9, 1.1, 1.3, 1.55, 1.9, 2.4)
# Dense gate and local gate. 2 uses an angular spline, 3 observes the third input.
SPECS = dict(P=('pair', 2), T=('third', 3), W=('linear', 3), S=('capped', 3),
             Wide=('wide', 2), PT=('pair', 3), TP=('third', 2), B=('base', 0),
             A=('spline', 0), U=('simple', 0), V=('spline', 0), Z=('pair', 2))


def pin(x):
    """Exact task via pairwise scores on f(x) = max(x,.1 x)."""
    u = np.maximum(x, .1*x)
    return -3*u-2*np.maximum(u[:, None, :]-u[:, :, None], 0).sum(2)


def raw(x, gate):
    p, m = np.maximum(x, 0), np.maximum(-x, 0)
    parts = [p, m]
    if gate == 'spline':
        parts.append(np.ones_like(p[:, :1]))
        parts.extend(np.maximum(t-a, 0) for a in HINGES for t in (p, m))
    if gate in ('simple', 'spline'):
        return np.concatenate(parts, axis=1)
    parts.extend(np.minimum(u[:, I], v[:, J]) for u, v in ((p, p), (m, m), (p, m), (m, p)))
    if gate != 'base':
        t = p.T.copy()
        q = np.clip(5*(t[None, :, :]/np.where(t > 0, t, 1)[:, None, :]-.9), 0, 1)
        ii = np.arange(10)
        q[ii, ii] = 0
        q *= (t > 0)[:, None, :]
        count = q.sum(1)
        for a, b in ((I, J), (J, I)):
            g = q[a, b]
            others = count[a]-g
            if gate == 'third':
                g = g*(1-.5*others)
            if gate == 'linear':
                g = g*(1-others)
            if gate == 'capped':
                g = g*(1-np.minimum(others, 1))
            parts.append((t[a]*g).T)
    if gate == 'wide':
        for a, b in ((I, J), (J, I)):
            parts.append(np.minimum(p[:, a], .5*p[:, b]))
    return np.concatenate(parts, axis=1)


def sparse_score(x, mode, coef):
    """Direct float64 evaluation. One opposite-signed correction per close pair."""
    i, j = I[:, None], J[:, None]
    lo = np.minimum(x.T[i[:, 0]], x.T[j[:, 0]])
    diff = x.T[I]-x.T[J]
    height = lo-2*abs(diff)
    edge, r = np.nonzero(height > 0)
    u, h = lo[edge, r, None], height[edge, r, None]
    if mode == 2:
        z = diff[edge, r, None] - u*KNOTS
    else:
        k = np.arange(10)
        other = np.broadcast_to(k, (45, 10))[(k != i) & (k != j)].reshape(45, 8)
        z = x[r[:, None], other[edge]]-.92*u
    val = (np.clip(10*z, 0, h)*coef.reshape(45, 8)[edge]).sum(1)
    ans = np.zeros_like(x)
    np.add.at(ans, (r, I[edge]), val)
    np.add.at(ans, (r, J[edge]), -val)
    return ans


def scores(x, method, scale, w, batch=4096):
    gate, mode = SPECS[method]
    out = np.empty(x.shape, float)
    for start in range(0, len(x), batch):
        rows = slice(start, start+batch)
        v = x[rows]
        f = raw(v, gate)
        cut = f.shape[1]*10
        z = f @ w[:cut].reshape(-1, 10)
        if scale:
            z += scale*pin(v)
        if mode:
            z += sparse_score(v, mode, w[cut:])
        out[rows] = z
    return out
