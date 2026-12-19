"""Simultaneous sign checks for fixed archived networks on fresh independent panels."""
import sys

import numpy as np
from az.panel import choices
from independent import delta
import audit

BLOCK = 32768
LIMIT = 2**22 // BLOCK
RATE = 2.**(-np.arange(6))/17
BOUNDS = np.log(np.array([640, 960])/.05)


def scores(ws, x):
    c, y = choices(ws, x)
    hit = (c == y).astype(float)
    pair = np.zeros_like(hit)
    for k in range(2, 10):
        a, b, v = delta(x, k)
        pair += np.where(c == a, v, np.where(c == b, -v, 0))/2
    return hit, pair


def switches(ws, x, donor):
    c, y = choices(ws, x)
    value = np.zeros_like(c, float)
    for k in range(2, 10):
        alt = x.copy()
        alt[:, k] = donor[:, k]
        q = choices(ws, alt)[0]
        a, b, first = delta(x, k)
        sign = ((c == a) & (q == b)).astype(float)-((c == b) & (q == a))
        value += sign*(first-delta(alt, k)[2])/2
    return (c == y).astype(float), value


def check(ws, idx, blocks=LIMIT, twin=False):
    seed = 5129700 if twin else 5129600
    rng = np.random.default_rng([seed+int(idx >= 1000), idx % 1000])
    wealth = np.zeros((2, len(RATE)))
    peak = np.zeros(3)
    cutoff = BOUNDS[0 if twin else 1]
    sums = np.zeros(2)
    accuracy = 0.
    for j in range(1, blocks+1):
        x = rng.standard_normal((BLOCK, 10))
        h, v = switches(ws, x, rng.standard_normal(x.shape)) if twin else scores(ws, x)
        gain = h[1]-h[0]
        contrast = v[1]-v[0]-.5*gain
        assert np.max(abs(contrast)) <= 16.5
        sums += [gain.sum(), contrast.sum()]
        step = RATE[:, None]*contrast
        wealth[0] += np.log1p(step).sum(1)
        wealth[1] += np.log1p(-step).sum(1)
        accuracy += np.log1p(.5*gain).sum()
        evidence = np.logaddexp.reduce(wealth, 1)-np.log(len(RATE))
        peak = np.maximum(peak, np.r_[evidence, accuracy])
        if peak[:2].max() >= cutoff and (twin or peak[2] >= cutoff):
            break
    return dict(n=j*BLOCK, means=sums/(j*BLOCK), peak=peak)


def switch_check(ws, idx):
    return check(ws, idx, blocks=LIMIT//2, twin=True)


if __name__ == "__main__":
    audit.execute(sys.argv[1], check, "directions")
    audit.execute(sys.argv[1], switch_check, "switches")
