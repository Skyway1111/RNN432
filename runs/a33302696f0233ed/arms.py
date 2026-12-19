"""Every challenge specifies a trajectory on the mask, and who else may adapt."""
from itertools import combinations

import numpy as np

from base import ETA, RID

FREE_N = 4
# Sum of steps for constant force through momentum, ignoring decay.
GAIN = ETA @ (1-.9**np.arange(1, len(ETA)+1))
SIMPLE = ('L', 'G', 'D', 'W', 'U', 'F', 'H')
RELEASE = ('S', 'one', 'many', 'grad', 'mag', 'rand', 'adam', 'sens', 'load',
           'first', 'single', 'gram', 'response')


def top(idx, score, n=16):
    return idx[np.argsort(-score[idx], kind='stable')[:n]]


def project(metric, p, forcing, pool, count):
    """Pivot a ridge-regularized Gram matrix by reduction of projected damage."""
    b = metric[pool] @ forcing
    a = metric[np.ix_(pool, pool)] + np.diag(1/(GAIN*p[pool]))
    pick = []
    score = b**2/a.diagonal()
    for _ in range(count):
        j = np.argmax(score)
        pick.append(j)
        col = a[:, j].copy()
        b -= col*(b[j]/a[j, j])
        a -= np.outer(col, col)/a[j, j]
        score = b**2/np.where(a.diagonal()>0, a.diagonal(), np.inf)
        score[pick] = -np.inf
    return pool[pick]


def scrambler(x, g, h):
    signs = np.ones((6435, 16))
    for i, row in enumerate(combinations(range(1, 16), 8)):
        signs[i, row] = -1
    v = signs*x
    energy = (v @ h*v).sum(1)/max(x @ h @ x, 1e-30)
    leak = v @ g/max(abs(g*x).sum(), 1e-30)
    return signs[np.argmin((energy-1)**2+leak**2)]


def select(seed, w, p, g, h, k, d, dk, y):
    rng = np.random.default_rng(1726000+seed%1000)
    masks = {name: top(RID, score) for name, score in
             dict(O=g*d, L=-g*d, G=abs(g), D=abs(d), W=abs(w), U=rng.random(len(w)),
                  F=p*g*g, H=h.diagonal(), K=g*dk).items()}
    o = masks['O']
    pool = np.setdiff1d(RID, o)
    x = np.zeros_like(w)
    x[o] = -d[o]
    load = h @ x
    greedy = project(h, p, x, pool, 16)
    releases = dict(S=greedy[:FREE_N], one=greedy[:1], many=greedy,
                    gram=project(k, p, x, pool, FREE_N))
    releases.update({name: top(pool, score, FREE_N) for name, score in
                     dict(grad=abs(g), mag=abs(w), rand=rng.random(len(w)), adam=p*g*g,
                          sens=h.diagonal(), load=abs(load), first=p*abs(load),
                          single=load**2/(h.diagonal()+1/(GAIN*p)), response=abs(y)).items()})
    out = dict(sham=rng.permutation(np.tile([-1., 1.], 8)),
               null=scrambler(x[o], g[o], h[np.ix_(o, o)]))
    out.update({'M_'+a: u for a, u in masks.items()})
    out.update({'S_'+a: u for a, u in releases.items()})
    return out


def interventions(model):
    """A is the acute undo at Z. e_* undo other masks at exactly its Euclidean length."""
    edit = {'A': ('O', 1.), 'mirror': ('O', -1.), 'half': ('O', .5),
            'sham': ('O', model['sham']), 'null': ('O', model['null'])}
    for key in SIMPLE:
        edit['a_'+key] = (key, 1.)
        edit['e_'+key] = (key, None)
    return edit


def edited(model, n, z):
    dist = np.linalg.norm((n-z)[..., model['M_O']], axis=-1, keepdims=True)
    for name, (key, scale) in interventions(model).items():
        q = model['M_'+key]
        u = n[..., q]-z[..., q]
        if scale is None:
            norm = np.linalg.norm(u, axis=-1, keepdims=True)
            scale = np.divide(dist, norm, out=np.zeros_like(dist), where=norm > 0)
        a = z.copy()
        a[..., q] = z[..., q]+u*scale
        yield name, a


def online(model):
    out = {'C': ('A', None), 'Cm': ('mirror', None), 'Ch': ('half', None),
           'Cs': ('sham', None), 'Cn': ('null', None),
           'Rfree': ('A', np.setdiff1d(RID, model['M_O'])),
           'outer': ('A', np.setdiff1d(np.arange(432), RID))}
    out.update({'c_'+s: ('e_'+s, None) for s in SIMPLE})
    out.update({s: ('A', model['S_'+s]) for s in RELEASE})
    return out


def snapshots(model, stock):
    n, z = stock['N'].astype(float), stock['Z'].astype(float)
    return {**stock, **dict(edited(model, n, z))}
