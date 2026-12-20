"""Simultaneous signs under exactly min-mass-distributed quartets, conditional on calibrations."""
from hashlib import sha256
import sys
import time

import numpy as np
from scipy.special import betainc, ndtr, ndtri

from panel import HERE, Panel, learners, rng, positive, rms
from stress import iid, local

NAMES = ('gain', 'C', 'Q', 'U*', 'G', 'iidRMS', 'flip50', 'boostLoss', 'boostGap')
LOOKS = (8192, 32768, 131072, 524288)
ALPHA = .05/(2*len(LOOKS)*len(NAMES)*304)
BATCH = LOOKS[0]


def sample(r):
    """Condition last on H by symmetry, thin by min(h,l)/h. Keep the actual H."""
    batches, proposed, accepted, need = [], 0, 0, BATCH
    while need:
        v = r.standard_normal((need+128, 10))
        i = np.arange(len(v))
        k = v.argmax(1)
        v[i, k], v[:, -1] = v[:, -1].copy(), v[i, k]
        b, a = np.partition(v[:, :9], -2, axis=1)[:, -2:].T
        take = np.flatnonzero(r.random(len(v))*ndtr(-a) < ndtr(b))
        proposed += len(v)
        accepted += len(take)
        batches.append(v[take[:need]])
        need = max(0, need-len(take))
    y = np.vstack(batches)
    p = object.__new__(Panel)
    p.i = i = np.arange(BATCH)
    p.x = x = y[:, :-1]
    p.a, p.b = a, b = x.argsort()[:, -1:-3:-1].T
    tmp = x.copy()
    tmp[i, a], tmp[i, b] = x[i, b], x[i, a]
    p.orders = np.vstack((x, tmp))
    p.h = y[:, 9]
    p.l = ndtri(ndtr(x[i, b])*r.random(BATCH))
    assert (p.h > x[i, a]).all() and (p.l < x[i, b]).all()
    ranks = [ndtr(-p.h)/ndtr(-x[i, a]), ndtr(p.l)/ndtr(x[i, b])]
    diag = [accepted, proposed, *[v.sum() for v in ranks]]
    return p, np.array(diag)


def score(p, w, scale, boost):
    x, y, wi, o = p.drive(w)
    z = p.final(x, y, wi)@o.T
    d = p.overlap(x, y, wi, o)[0]
    win, t = p.summary(z, d)[:2]
    c = np.abs((o[p.a]-o[p.b])*(x-y)).sum(1)/4
    g = np.sqrt((local(z)[0]**2).mean(0))
    factors = [positive(c), positive(rms(z)), scale['U'], positive(g), scale['iidRMS'], scale['flip50']]
    if not boost:
        return d, t, factors, win
    delta = (x-y)/8
    z2 = p.final(x+delta, y-delta, wi)@o.T
    d2 = p.overlap(x+delta, y-delta, wi, o)[0]
    return d, t, factors, win, p.summary(z2), d2 > t


def trial(p, ws, scale):
    d0, t0, s0, y0, edit, pred = score(p, ws[0], scale[0], True)
    d1, t1, s1, y1 = score(p, ws[1], scale[1], False)
    pairs = [(y1, y0)] + [(d0/a > t1/b, d1/b > t0/a) for a, b in zip(s0, s1)]
    pairs.extend([(y0, edit), (pred, edit)])
    return np.array([[(a & ~b).sum(), (~a & b).sum()] for a, b in pairs])


def verdict(counts):
    """Condition on discordance. At equality tail Pr[Bin(n,1/2)>=a]=I_.5(a,b+1)."""
    hi, lo = counts.max(1), counts.min(1)
    p = betainc(np.maximum(hi, 1), lo+1, .5)
    return np.where((hi > 0) & (p < ALPHA), np.sign(counts[:, 0]-counts[:, 1]), 0)


def one(i, ws, u, pilot):
    base = 5189700 if pilot else 5189600
    r = rng([base, i])
    x, eta = r.standard_normal((2, 16384, 10))
    scales = [dict(iid(w, x, eta), U=pooled) for w, pooled in zip(ws, u)]
    q = rng([base+1, i])
    counts = np.zeros((len(NAMES), 2), int)
    first = np.zeros(len(NAMES), int)
    diag, n = np.zeros(4), 0
    record = np.full((len(LOOKS), len(NAMES), 2), -1, int)
    for j, stop in enumerate(LOOKS):
        while n < stop:
            p, trace = sample(q)
            diag += trace
            counts += trial(p, ws, scales)
            n += BATCH
        record[j] = counts
        v = verdict(counts)
        if ((first*v) < 0).any():
            raise ArithmeticError('conflicting certified signs')
        first[first == 0] = v[first == 0]
        if first.all():
            break
    calibration = [[s[k] for k in ('U', 'iidRMS', 'flip50')] for s in scales]
    return n, first, record, diag, calibration


def report(ns, signs, record, diag):
    print('family 0.05, per direction and look', ALPHA, 'look sizes', LOOKS)
    print('diagnostics n', ns.sum(), 'stops', np.unique(ns, return_counts=True))
    a, p, h, l = diag.sum(0)
    print(f'accept {int(a)}/{int(p)}={a/p:.7f} vs 255/256, mean H,L quantile {h/ns.sum():.7f} {l/ns.sum():.7f}')
    if len(ns) != 304:
        return
    for group, s in [('A', slice(0, 176)), ('B', slice(176, None))]:
        v = signs[s]
        print(group, 'certified +,−,unresolved. + is gain, Y01>Y10, actual loss or score overprediction')
        for j, name in enumerate(NAMES):
            print(name, *[sum(v[:, j] == sig) for sig in [1, -1, 0]])
        print('direction changes certified among gains, row below half, column above, columns', NAMES[1:7])
        for j, name in enumerate(NAMES[1:7], 1):
            print(name, *((v[:, 1:7] == -1) & ((v[:, 0] > 0) & (v[:, j] > 0))[:, None]).sum(0))
        print('first 8192, unbiased independent means + signed discordance, D shares C Q U* G iidRMS flip50')
        y = (record[s, 0, :, 0]-record[s, 0, :, 1]).mean(0)/LOOKS[0]
        print(y, .5*(1-y[1:7]/y[0]))


def main(mode):
    pilot = mode == 'quick'
    seeds, w = learners(pilot)
    with np.load(HERE/('pilot.npz' if pilot else 'main.npz')) as src:
        assert np.array_equal(src['seeds'], seeds)
        u = src['data'][:, [list(src['keys']).index(k+'.U') for k in 'WF']]
    t0 = time.process_time()
    rows = []
    for i, ws in enumerate(w):
        rows.append(one(i, ws[[1, 3]], u[i], pilot))
        if i % 32 == 0 or i+1 == len(w):
            print('signs', i+1, 'n', sum(r[0] for r in rows), 'cpu', time.process_time()-t0, flush=True)
    ns, signs, record, diag, calibration = (np.array(col) for col in zip(*rows))
    report(ns, signs, record, diag)
    print('count sha256', sha256(record.tobytes()).hexdigest())
    arrays = dict(seeds=seeds, names=NAMES, ns=ns, counts=record, signs=signs, diag=diag, calibration=calibration)
    if not pilot:
        np.savez_compressed(HERE/'finite.npz', **arrays)


if __name__ == '__main__':
    main(sys.argv[1])
