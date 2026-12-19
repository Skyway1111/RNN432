"""Post-hoc sensitivity to FP32 rounding and individual training starts."""
import numpy as np
from common import CAPS, OUT, STREAM, group, load, unpack
from forecast import BIG, VARIANTS
import line


def trace():
    rng = STREAM(2355000)
    w = group(1)
    for j in range(5):
        i = int(rng.integers(192))
        a, r, o = unpack(w[i])
        p = rng.permutation(16)
        s = np.exp(rng.uniform(-1, 1, 16))
        rng.standard_normal((10, 8192))
    assert i == 11
    alt = np.r_[a[p] * s, (r[p][:, p] * s[:, None] / s).ravel(), (o[:, p] / s).ravel()]
    g = line.geometry(3)
    for cap in (CAPS[3], BIG):
        y, c, z = line.solve(np.stack([w[i], alt]), g, line.schedule(3), cap, rays=True)
        n = c[:, 1].min()
        prefix = np.average(np.diff(z[:, :2*n, 0].astype(float), axis=0)[0],
                            weights=g[:n, 27].astype(float).repeat(2))
        print('g1 start', 2160000+i, 'trial', j, 'cap', cap, 'faces', c[:, 1],
              'delta', y[1]-y[0], 'common-prefix delta', prefix,
              'changed terminal indices', np.flatnonzero(z[0, :2*n, 1] != z[1, :2*n, 1]))
    for g in (0, 1, 2):
        a = load(OUT / f'pred{g}.npz')
        wide = a['extra'][:, :, VARIANTS.index('wide')]
        delta = wide[:, :, 0] - a['pred'][:, :, 0, 0]
        different = wide[:, :, 2] != a['line'][:, :, 1]
        print('group', g, 'wide vs line', delta.size, 'changed face counts', different.sum(),
              'max absolute delta', abs(delta).max(), 'RMS', np.sqrt((delta**2).mean()),
              'max with same face count', abs(delta[~different]).max())


def failures(g):
    losses = []
    for h in range(g, 9, 2):
        a = load(OUT / f'obs{h}.npz')
        n = int(a['n'])
        p = a['hit'].sum(1) / n
        v = p * (1-p) * n / (n-1)
        pred = load(OUT / f'pred{h}.npz')['pred'][:, -1, :2, 0]
        losses.append(np.column_stack([(pred-p[:, None])**2 - v[:, None]/n,
                                      v/(CAPS[-1]//2880)]))
    a = np.mean(losses, 0)
    omit = a.sum(0) - a
    cond = load(OUT / f'cond{g}.npz')
    p = load(OUT / f'obs{g}.npz')['hit'].sum(1) / n
    for b, name in enumerate(('line', 'flow')):
        i = (a[:, b] / a[:, 2]).argmax()
        ratio = omit[:, b] / omit[:, 2]
        print(g, name, 'high vs dense, range omitting any one start', ratio.min(), ratio.max())
        terms = cond[f'1_parts{b}'][i].mean(0)
        outer = cond[f'1_outer{b}'][i].mean() - p[i]
        y = cond['1_pred'][i, -1 if b else 0]
        assert abs(terms.sum() + outer - y + p[i]) < 1e-12
        print('worst start', 2160000+i, 'first direction, all proposed anchors,'
              ' pre, tie, checked, rescue and outer ×1000', np.round(1000*np.r_[terms, outer], 4))
    rel = omit[:, 0] / omit[:, 1]
    print(g, 'high line/flow omitting any one start', rel.min(), rel.max())


if __name__ == '__main__':
    trace()
    failures(1)
    failures(2)
