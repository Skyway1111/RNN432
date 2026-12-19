"""Post hoc fourth/fifth gap challenge on new orbits. The inspected starts stay fixed."""
from pathlib import Path
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from cases import with_i
from core import ROOT, setup
import report
from score import forward


def challenge(seed):
    rng = np.random.default_rng(seed)
    panels = []
    count = 0
    for _ in range(16):
        x = rng.normal(size=(65536, 10))
        order = x.argsort(1)[:, ::-1]
        m, _, t, v, r, p = ndtr(np.take_along_axis(x, order[:, :6], 1)).T
        a = 1-m
        c = (v+r)/2
        limit = np.minimum(t-c, c-p)
        lo = np.minimum((v-r)/2, limit-(v-r)/2)
        hi = limit-lo
        ok = (np.maximum.reduce([2*lo, t-c-hi, c-p-hi]) < a)
        ok &= (a < np.minimum.reduce([2*hi, t-c-lo, c-p-lo]))
        count += ok.sum()
        xx = x[ok]
        i = np.arange(len(xx))
        M, T, V, R = order[ok][:, (0,2,3,4)].T
        both = np.stack([xx]*4)
        half = np.stack([lo[ok],hi[ok]]*2)
        both[:, i, V] = ndtri(c[ok]+half)
        both[:, i, R] = ndtri(c[ok]-half)
        both[2:, i, M], both[2:, i, T] = both[2:, i, T], both[2:, i, M]
        flat = both.reshape(-1,10)
        y = with_i(flat)
        np.testing.assert_array_equal(y['Z'], np.concatenate([T,M,M,T]))
        np.testing.assert_array_equal(y['I'], y['Z'])
        np.testing.assert_array_equal(y['H'], np.concatenate([M,T,T,M]))
        panels.append(both)
    out = np.concatenate(panels, 1)[:, :8192]
    print('PCG64', seed, 'eligible', count, 'of', 2**20, 'used quartets', out.shape[1])
    x = out.reshape(-1,10)
    y = with_i(x)
    return x, y['Z'], y['H']


def run(folder):
    w = np.load(folder/'suffix.npz')['w'][:, -1].astype(float)
    report.draws = np.random.default_rng(929400).integers(len(w),size=(20000,len(w)))
    for seed in (929900,929901):
        x, one, two = challenge(seed)
        i = np.arange(len(x))
        def margins(p):
            z = forward(p,x)
            return z[i,one]-z[i,two]
        gaps = np.array([[margins(p) for p in row] for row in w])
        for key, fn in [('sign',np.sign), ('raw',lambda x:x)]:
            z,h,j = fn(gaps).mean(2).T
            for label, arr in [('Z',z),('H',h),('I',j),('Z-H',z-h),('I-H',j-h),
                               ('outer mean minus H',(z+j)/2-h)]:
                report.summary(key+' '+label, arr)


if __name__ == '__main__':
    setup()
    run(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT)
