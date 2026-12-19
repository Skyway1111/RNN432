"""Single-factor perturbations of the archived rank rule, with common backgrounds."""
from functools import lru_cache
import hashlib
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri, betaincinv
from az.model import NAMES, load, noisy

import eliminate as old

ROOT = Path(__file__).parent
ARCH = ROOT/".cache/old"
N = 256
LEVEL = N*old.LEVEL


def archive(count):
    with np.load(ARCH/"boundary.npz") as d:
        scores = d["both"][:, -1, 0].reshape(2, 6, 24)
        digests = d["model"].reshape(2, 6, 24)
    for g, sigma in enumerate((.002, .004)):
        hits = np.load(ARCH/f"boundary_{g}.npy").reshape(6, 24)/2**22
        for b, name in enumerate(NAMES):
            for j, w in enumerate(noisy(load(name), sigma, count, 2087400+10*g+b)):
                assert hashlib.sha256(b"".join(x.tobytes() for x in w)).hexdigest() == digests[g, b, j]
                yield w, scores[g,b,j], hits[b,j]


def interleave(m, dim, seed=2150000):
    # Equal-weight interval centroids on each probability axis. Shuffle finite ranks independently.
    rng = np.random.default_rng(seed)
    return (np.stack([rng.permutation(m) for _ in range(dim)],1)+.5)/m


@lru_cache(24)
def intervention(flags="", n=N):
    x, idx, w, size, factor = old.rule(n)
    h = np.arange(len(x))
    i, j, k = idx.T
    free = np.argsort(x,axis=1)[:,::-1]
    free = free[(free!=k[:,None]) & (free!=j[:,None]) & (free!=i[:,None])].reshape(-1,7)
    cdf = ndtr(x[h[:,None],free])
    f = cdf[:,0]
    y = cdf[:,1]/f
    lower = cdf[:,2:]/cdf[:,1,None]
    rng = np.random.default_rng(old.LAYOUT)
    m = len(h)
    _, wf = old.atoms(rng,m,6,1.5)
    _, wd = old.atoms(rng,m,7,1.3,.30)
    _, wz = old.atoms(rng,m,6,1.3)
    _, wy = old.atoms(rng,m,6)
    new = interleave(m, 9)
    keep = w.copy()
    if 'F' in flags:
        f = betaincinv(7,4,new[:,0])
        keep /= wf
    d = size[:,1]
    z = size[:,0]/(1-d)
    if 'D' in flags:
        d = 1-np.sqrt(1-new[:,1])
        keep /= wd
    if 'Z' in flags:
        z = new[:,2]
        keep /= wz
    if 'Y' in flags:
        y = new[:,3]**(1/6)
        keep /= wy
    if 'L' in flags:
        lower = -np.sort(-new[:,4:],axis=1)
    if 'm' in flags:
        # Smallest of five given the remaining four.
        lower[:,-1] = lower[:,-2]*new[:,4]
    if 'M' in flags:
        # Largest of five given the remaining four.
        lower[:,0] = lower[:,1]+(1-lower[:,1])*new[:,4]
    if 'P' in flags:
        free = np.take_along_axis(free,np.random.default_rng(2150001).permuted(
            np.tile(np.arange(7),(m,1)),axis=1),1)
    v = z*(1-d)
    sp = np.stack([v,d,(1-d)*(1-z)],1)
    keep /= keep.sum()
    # Avoid numerical drift in coordinates not being replaced.
    if not set("FDZ").intersection(flags):
        sp = size
    x2 = x.copy()
    if set("FDZ").intersection(flags):
        x2[h[:,None],idx] = ndtri(np.column_stack([f+(1-f)*(v+d),f+(1-f)*v,f]))
    if set("FYLPmM").intersection(flags):
        x2[h[:,None],free] = ndtri(f[:,None]*np.column_stack([np.ones(m),y,y[:,None]*lower]))
    if not set("FDZY").intersection(flags):
        coeff, keep = factor, w
    else:
        coeff = old.calibrate(idx,keep,sp,n)
    return x2, idx, keep, sp, coeff


def diagnose(w, flags, n=N, high=4.):
    x, idx, wm, sp, coeff = intervention(flags,n)
    ret = old.integrate(w,x,idx,high=high)
    score = ret[:,:3]
    return [np.sum(coeff*score), wm @ score.sum(1)]


def dev(count, groups):
    rows = list(archive(count))
    y = np.array([r[2] for r in rows]).reshape(2,-1)
    v = y*(1-y)*2**22/(2**22-1)
    for group in groups:
        p = np.array([diagnose(w,group,high=8. if 'H' in group else 4.) for w,_,_ in rows])
        if not group:
            np.testing.assert_array_equal(p[:,0], [r[1] for r in rows])
        err = p.reshape(*y.shape,2) - y[:,:,None]
        loss = ((err**2 - v[:,:,None]/2**22).mean(1)/(v.mean(1)[:,None]/80000))
        print(f'{group or "old":10}',"bias x1e3 (calibrated and raw)",(err.mean(1)*1e3).round(4).tolist(),
              "MSE/iid",loss.round(3).tolist(),flush=True)


if __name__ == "__main__":
    dev(int(sys.argv[1]),sys.argv[2:] or ("","L","YL","Y","FDZ","P","FDZYLP","H"))
