"""Exploratory control. Keep the same lines, replace analytic integration with pointwise counts."""
from functools import cache
from time import process_time

import numpy as np
from scipy.special import ndtr, ndtri, roots_legendre

from analyze import accuracy, fmt, resample, ci95
from az.model import SAMPLE_OPS, NAMES, load
from eliminate import LEVEL, SETUP, PER_LINE, rule
from study import PRIMARY, DRAW, ROOT, read_forecasts, suite


@cache
def design(n, order):
    x, idx, _, sp, f = rule(n)
    work = SETUP+PER_LINE*len(x)
    blocks = []
    for k in np.unique(idx[:, 2]):
        keep = idx[:, 2] == k
        z = x[keep]
        i, j, _ = idx[keep].T
        t = np.arange(len(z))
        deg = 2 if order == 4 and k < 8 else order
        b, a = roots_legendre(deg)
        top = ndtr(-np.column_stack([z[:, k], z[t, j], z[t, i]]))
        bottom = np.column_stack([top[:, 1:], np.zeros(len(t))])
        u = top[:, :, None]+(.5+.5*b)*(bottom-top)[:, :, None]
        vals = -ndtri(u)
        weights = (sp[keep]*f[keep])[:, :, None]*(a/2)
        labels = idx[keep][:, [1, 2, 0], None]
        blocks.append((k, z, vals, weights, labels))
        # Three CDFs per line. Dense prefix shared up to slot k. Inverse CDF and 20 scalar ops per node.
        work += len(t)*(30+272*k+3*deg*(176+272*(9-k)+30))
    np.testing.assert_allclose(sum(b[3].sum() for b in blocks), 1.)
    return blocks, int(work)


def point(w, n, order, check=False):
    blocks, charge = design(n, order)
    total = 0.
    for k, z, vals, weights, labels in blocks:
        h = 0.
        for t in range(k):
            h = np.maximum(0., h + z[:, t, None]*w.Wi) @ w.Wh.T
        state = np.maximum(0., h[:, None, None, :]+vals[..., None]*w.Wi)
        for t in range(k+1, 10):
            state = np.maximum(0., state @ w.Wh.T + z[:, None, None, t, None]*w.Wi)
        guesses = (state @ w.Wo.T).argmax(-1)
        if check:
            from az.model import logits
            import torch
            x = np.broadcast_to(z[:, None, None, :], vals.shape+(10,)).copy()
            x[..., k] = vals
            np.testing.assert_equal(x.argsort(-1)[..., -2], np.broadcast_to(labels, vals.shape))
            pred = logits([w], torch.tensor(x).reshape(1, -1, 10))[0].argmax(-1)
            np.testing.assert_equal(guesses, pred.numpy().reshape(vals.shape))
        total += np.sum((guesses == labels)*weights)
    return total, charge


def main(trial):
    start = process_time()
    orders = (1, 2, 4)
    print("Point controls, order 4 uses order 2 before position 9. Work per budget for 1/2/4")
    for n in PRIMARY:
        print(n, *(design(n, m)[1] for m in orders))
        for m in orders:
            point(load("example"), n, m, check=True)
    print("Class labels and direct Torch passes agree for all clean ARC points.")
    if trial:
        return
    d = read_forecasts()
    with np.load(ROOT/"observed.npz") as ref:
        truth = accuracy(ref)
    cases = list(suite())
    rng = np.random.default_rng(2087200)
    for group, size in DRAW.items():
        ids = np.flatnonzero(d["group"] == group)
        assert list(d["base"][ids]) == list(np.repeat(NAMES, size))
        y = truth[ids]
        v = y*(1-y)/(1.-2.**-22)
        full = v[:, None]/(LEVEL*np.array(PRIMARY)//SAMPLE_OPS)
        exact = d["both"][ids][:, np.array(PRIMARY)-1, 0, 0]
        for m in orders:
            out = np.array([[point(cases[r][-1], n, m) for n in PRIMARY] for r in ids])
            x, c = out[..., 0], out[..., 1]
            e = (x-y[:, None])**2-v[:, None]/2**22
            delta = (((exact-y[:, None])**2-(x-y[:, None])**2)/full).mean(1)
            reps = np.mean([resample(block[:, None], size, rng) for block in delta.reshape(6, size)], axis=0)
            print(group, m, "full", fmt(e.mean(0)/full.mean(0)),
                  "spent", fmt(e.mean(0)/(v[:, None]/(c//SAMPLE_OPS)).mean(0)),
                  "normalized exact minus point, 95%", fmt([delta.mean(), *ci95(reps[:, 0])]),
                  "over cap", np.sum(c > LEVEL*np.array(PRIMARY)), flush=True)
    print("Control CPU", round(process_time()-start, 3))


if __name__ == "__main__":
    import sys
    main("--trial" in sys.argv)
