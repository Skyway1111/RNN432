"""Independently propagate 16 source and 16 receiver tangents forward at each saved border."""
import sys
import time

import numpy as np
from scipy.special import erfc

from design import FAMILIES, indices, layout
from probe import models


def verify(w, d):
    a = w[:16]
    r = w[16:272].reshape(16, 16)
    o = w[-160:].reshape(10, 16)
    x, t, u, ints = (d[k] for k in ("x", "t", "u", "ints"))
    n = len(x)
    row, cell, side = np.where((ints > u[:, None, None]) & np.isfinite(ints))
    b = ints[row, cell, side]
    pair = d["chosen"][0]
    identity = np.eye(16)
    c = int(d["chosen"][FAMILIES.index("pulse"), 0, 0])
    original = x.copy()
    original[np.arange(n), t] = -np.inf
    previous = original.argsort(axis=1)[:, -2:]
    scores = np.zeros((len(row), 32))
    next_best = np.zeros(len(row), int)
    active = np.zeros(len(row), bool)
    for k in range(2, 9):
        keep = np.flatnonzero(t[row] == k)
        pos = row[keep]
        history = x[pos]
        history[:, k] = b[keep]
        h = np.zeros((len(keep), 16))
        plus, minus = pair[pos].T
        ix = np.arange(len(pos))
        for p in range(10):
            z = h @ r.T + history[:, p:p+1]*a
            h = np.maximum(z, 0)
            if p == k:
                active[keep] = h[:, c] > 0
                tangent = identity*((z > 0)*a)[:, None, :]
            if p > k:
                tangent = (r @ tangent)*(z > 0)[:, :, None]
                if p == k+1:
                    impact = tangent[ix, :, plus] - tangent[ix, :, minus]
                    tangent = np.concatenate((tangent, identity*impact[:, :, None]), axis=2)
        y = h @ o.T
        y[:, k] = -np.inf
        rival = next_best[keep] = y.argmax(1)
        diff = o[k]-o[rival]
        m = np.einsum("bi,bij->bj", diff, tangent)
        scores[keep] = m/m[:, :16].sum(1)[:, None]

    density = np.sqrt(2/np.pi)*np.exp(-b*b/2)/erfc(u[row]/np.sqrt(2))
    q = np.zeros((n, 32))
    np.add.at(q, row, ((2*side-1)*density)[:, None]*scores)
    ctrl = np.argsort(-q[:, :16], kind="stable")[:, 0]
    low = q[:, :16].copy()
    low[np.arange(n), ctrl] = np.inf
    misses = np.count_nonzero((ctrl != pair[:, 0]) | (low.argmin(1) != pair[:, 1]))
    g = q[np.arange(n), pair[:, 0]]-q[np.arange(n), pair[:, 1]]
    errors = [abs(g-d["slopes"][0, 0]).max(), abs(q[:, 16:]-d["alpha"]).max()]
    sign = np.where(q[:, 16:] < 0, -1, 1)
    sign_diff = np.count_nonzero(sign != d["signs"][0])
    v = scores[:, :16]
    norm = abs(v).sum(1)
    # Source polarities include both choices. A flat response still gets a deterministic pair.
    features = np.stack([np.ones(len(row)), next_best == previous[row, side], active,
                         abs(v[:, c])/norm, abs(v).argmax(1) == c, norm > 2,
                         (a[pair[row]] < 0).all(1), (a[pair[row]] > 0).all(1)])
    return errors, (misses, sign_diff), np.stack([features[:, side == k].sum(1) for k in (0, 1)])


def main(phase):
    start = time.process_time()
    w = models()
    checks = []
    for i in indices(phase):
        with np.load(layout(phase, i)) as data:
            checks.append(verify(w[i], dict(data)))
    err, mismatch, group = (np.stack(v) for v in zip(*checks))
    print("forward tangent check", phase, "max path slope and receiver errors", err.max(0),
          "pair misses and receiver sign mismatches", mismatch.sum(0))
    rng = np.random.default_rng(5158002)
    boot = rng.multinomial(len(group), np.full(len(group), 1/len(group)), size=20000)
    print("Unedited interior roots. Expected rival is B at entry, A at exit."
          " Ratio of pooled counts, paired start resamples 5158002, pointwise 95%.")
    for k, kind in enumerate(("entry", "exit")):
        r = group[:, k]
        print(kind, int(r[:, 0].sum()))
        x = r.sum(0)
        draw = boot @ r
        limits = np.quantile(draw/draw[:, :1], [.025,.975], axis=0)
        for j, name in enumerate(("expected rival", "pulse gate open", "pulse share of absolute derivative",
                                  "pulse largest absolute derivative", "sum of absolute velocities >2",
                                  "selected pair both negative inputs", "selected pair both positive inputs"), 1):
            print(f"{name:36s} {x[j]/x[0]:.6f} [{limits[0,j]:.6f},{limits[1,j]:.6f}]")
    print("tangent CPU", round(time.process_time()-start, 3))
    assert err.max() < 1e-6


if __name__ == "__main__":
    main(sys.argv[1])
