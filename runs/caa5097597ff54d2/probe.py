"""Measure the final pair term and oriented routing through the last 16 gates."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from subprocess import check_output
import sys
import time

import numpy as np
from scipy.special import ndtr, ndtri, logsumexp

HERE = Path(__file__).resolve().parent
CACHE = HERE / '.cache'
SOURCE = '144c9320f1f5ffa892745c7d0361045589662024:runs/a0f121497e34cbd7/ordinary.npz'
HASH = 'af57f92caf6efe3e9b6cbeb0f5113f6e180fd2c9bff58b0982b9f6220229a85a'
STEPS = 2**np.arange(14, 21)
PERFECT = 41/220
TARGET = .75*PERFECT
N = 16384
DEV, TEST = np.arange(96), np.arange(96, 192)
BASIC = ['G', 'acc', 'ce', 'high', 'low', 'mid']
EPS = 1e-12


def archive(ids, stages):
    """Only hand the requested (start, age) block to the caller."""
    f = check_output(['git', 'show', SOURCE])
    assert sha256(f).hexdigest() == HASH
    with np.load(BytesIO(f)) as z:
        np.testing.assert_array_equal(z['init'], 2160000 + np.arange(192))
        steps = z['steps'].tolist()
        pos = [steps.index(int(STEPS[j])) for j in stages]
        w = z['earlier'][ids]
        data = np.stack([w[:, k] if k < len(steps)-1 else z['W'][ids] for k in pos], 1)
    assert np.isfinite(data).all()
    return data.astype(float)


def unpack(w):
    return w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)


def prefix(w, x):
    a, r, _ = unpack(w)
    h = np.maximum(x[:, :1]*a, 0)
    for v in x.T[1:]:
        h = np.maximum(h @ r.T + v[:, None]*a, 0)
    return h @ r.T


class Panel:
    """Average both orientations. Condition the last draw on its rank stratum."""
    def __init__(self, seed, n=N):
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n, 9))
        i = np.arange(n)
        a, b = (-x).argsort(1)[:, :2].T
        m, s = x[i, a], x[i, b]
        y = x.copy()
        y[i, a], y[i, b] = s, m
        self.p = np.concatenate([x, y])
        self.m, self.s = m, s
        self.a, self.b = np.stack([a, b]), np.stack([b, a])
        self.label = np.stack([self.a, self.b, np.full_like(self.a, 9)])
        h, l = ndtr(-m), ndtr(s)
        self.mass = np.stack([h, l, 1-h-l])
        u, v, q = rng.random((3, n))
        self.last = np.stack([-ndtri(h*u), ndtri(l*v), ndtri(l + q*(1-h-l))])
        self.v = (np.array([1, -1, 0])[:, None] - (h-l))/2
        assert np.all((self.last[0] > m) & (self.last[1] < s)
                      & (s < self.last[2]) & (self.last[2] < m))

    def measure(self, w, structure=True, check=False):
        wi, _, wo = unpack(w)
        n = self.m.size
        z = prefix(w, self.p).reshape(2, n, 16)
        h = np.maximum(z + self.last[:, None, :, None]*wi, 0)
        out = h @ wo.T
        pred = out.argmax(-1)
        top = (pred == self.a)*1. - (pred == self.b)
        cond = (self.mass*self.v*top.mean(1)).mean(1)
        g = float(cond.sum())
        if not structure:
            return g
        id2 = np.arange(2)[:, None]
        i = np.arange(n)
        truth = out[np.arange(3)[:, None, None], id2, i, self.label]
        ce = logsumexp(out, -1) - truth
        correct = pred == self.label
        ca = (self.mass*correct.mean(1)).sum(1)/self.mass.sum(1)
        row = dict(G=g, acc=(correct.mean(1)*self.mass).sum()/n,
                   ce=(self.mass*ce.mean(1)).sum()/n, high=ca[0], low=ca[1], mid=ca[2])
        # Orientation difference cancels any suffix-only cue, including a constant bias.
        a, b = self.a[0], self.b[0]
        signed = wo[a]-wo[b]
        path = (h[:2, 0] - h[:2, 1]) * (.5*signed)
        mixed = path[0] - path[1]
        d = out[:2, id2, i, self.a] - out[:2, id2, i, self.b]
        if check:
            np.testing.assert_allclose(d.mean(1), path.sum(-1), atol=1e-10)
            dz = z[0]-z[1]
            sec = np.divide(h[:2, 0]-h[:2, 1], dz, out=np.zeros_like(path), where=dz != 0)
            np.testing.assert_allclose(mixed, .5*signed*dz*(sec[0]-sec[1]), atol=1e-10)
            assert sec.min() >= 0 and sec.max() < 1+1e-7
        # Overlap of H and L prioritizes prefixes where both branches matter.
        u = self.mass[0]*self.mass[1]
        u = u/u.sum()
        mean = lambda x: float(u @ x)
        rms = lambda x: np.sqrt(mean(x*x)+EPS)
        scale = np.sqrt(mean((d*d).mean((0, 1)))) + EPS
        noise = (d[0, 0]-d[0, 1])/2
        row.update(logscale=np.log(scale), Hbias=rms(noise)/scale,
                   neg=mean(mixed[:, wi < 0].sum(1))/scale,
                   strict=mean(correct[:2].all((0, 1))))
        # Weighted cross moment between the desired and actual changes in old scores.
        label = np.eye(9)[a]-np.eye(9)[b]
        read = wo[:9]-wo[:9].mean(0)
        dh = (h[:2, 0]-h[:2, 1])/2
        kernel = (label.T @ (u[:, None]*(dh[0]-dh[1]))) @ read.T
        old = (label.T @ (-u[:, None]*dh[1])) @ read.T
        for name, mat in [('swapcos',kernel),('oldcos',old)]:
            row[name] = mat.trace()/(np.sqrt(8)*np.linalg.norm(mat)+EPS)
        # Gate participation uses the RMS slope jump, including units of either sign.
        threshold = -z/np.where(wi, wi, EPS)
        active = (self.last[1, :, None] < threshold) & (threshold < self.last[0, :, None])
        exposure = u @ active.mean(0)
        strength = np.linalg.norm(read, axis=0)*abs(wi)*np.sqrt(exposure)
        row['allcount'] = strength.sum()**2/(strength@strength+EPS)
        err = u @ np.minimum((threshold-self.m[:, None])**2, 4).mean(0)
        row['Pthreshold'] = np.sqrt(err[wi > 0].min(initial=4))
        # Static, position-specific comparators for forecasting wrong destinations.
        detector = np.where(wi > 0, err, np.inf).argmin() if (wi>0).any() else err.argmin()
        distance = (kernel.diagonal()[:,None] + kernel.diagonal() - kernel - kernel.T)/scale
        group = 9*np.minimum(a,b)+np.maximum(a,b)
        den = np.bincount(group, self.mass[0], minlength=81)
        num = np.bincount(group, self.mass[0]*correct[0].mean(0), minlength=81)
        hit = (num/np.maximum(den, EPS)).reshape(9,9)
        return row, (detector, distance, hit+hit.T)


def run(ids, stages, mode, n=N):
    weights = archive(ids, stages)
    t = time.process_time()
    rows, context = [], []
    for i, ws in zip(ids, weights):
        p = Panel(5110000+i, n)
        obs = [p.measure(w, check=(i == ids[0])) for w in ws]
        rows.append([list(z.values()) for z, _ in obs])
        context.append(obs[0][1])
        if len(rows) % 16 == 0 or len(ids) <= 2:
            print(mode, 'starts', len(rows), 'cpu', round(time.process_time()-t, 2))
    arr = np.array(rows)
    names = np.array(list(obs[0][0]))
    assert np.isfinite(arr).all() and names[:len(BASIC)].tolist() == BASIC
    if mode == 'smoke':
        print(names, arr[0, :, :6])
    else:
        det, dist, hit = map(np.stack, zip(*context))
        np.savez(CACHE/f'{mode}.npz', obs=arr, names=names, ids=ids,
                 steps=STEPS[stages], detector=det, dist=dist, hit=hit)
        print(mode, arr.shape, sha256(arr.tobytes()).hexdigest())


if __name__ == '__main__':
    CACHE.mkdir(exist_ok=True)
    tasks = dict(smoke=(DEV[:2], np.arange(7)), develop=(DEV, np.arange(7)), start=(TEST, [0]))
    mode = sys.argv[1]
    run(*tasks[mode], mode)
