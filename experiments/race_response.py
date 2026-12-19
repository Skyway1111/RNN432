"""Separate the error in the gap response from the error in assigning contexts to positions.

Finding: research/angles/race.md
"""
import numpy as np
import torch as th
from scipy.special import ndtr, ndtri

from az import bench
from az.estimators import race
from az.model import NAMES, load, logits


def reference(ws, f, steps):
    """Dense midpoint integration over the true conditional gap CDF, used only as a diagnostic."""
    s, i = np.indices(f.pair.shape).reshape(2, -1)
    q = f.pair[s, i]
    p = np.where(f.upper[i], f.pair[1 - s, i], f.other[i])
    d = -np.log1p(-(np.arange(steps) + 0.5)/steps)/3
    x = np.repeat(f.x[i, None, :], steps, axis=1)
    for j, speed in ((p, 2), (q, 1)):
        x[np.arange(len(i)), :, j] = -ndtri(ndtr(-f.x[i, j, None]) * np.exp(-speed*d))
    device = "cuda" if th.cuda.is_available() else "cpu"
    x = th.as_tensor(x.reshape(-1, 10), device=device)
    y = th.as_tensor(q, device=device)
    out = []
    for w in ws:
        pred = logits([w], x[None]).argmax(2).reshape(-1, steps)
        out.append((pred == y[:, None]).double().mean(1).cpu().numpy().reshape(f.pair.shape))
    return np.stack(out)


def populations(ws):
    """Conditional accuracy given the nearer tie type, label slot and competing slot."""
    device = "cuda" if th.cuda.is_available() else "cpu"
    gen = th.Generator(device=device).manual_seed(14)
    hits = th.zeros(len(ws), 200, device=device, dtype=th.float64)
    counts = th.zeros(200, device=device, dtype=th.float64)
    for _ in range(8):
        x = th.randn(2**17, 10, generator=gen, device=device, dtype=th.float64)
        values, positions = x.topk(3, dim=1)
        a, b, c = (-th.special.log_ndtr(-values)).T
        p, q, r = positions.T
        upper = a - b < b - c
        cell = upper.long()*100 + 10*q + th.where(upper, p, r)
        counts.scatter_add_(0, cell, th.ones_like(cell, dtype=counts.dtype))
        for start in range(0, len(ws), 8):
            batch = ws[start:start+8]
            correct = logits(batch, x[None].expand(len(batch), -1, -1)).argmax(2) == q
            hits[start:start+8].scatter_add_(1, cell.expand_as(correct), correct.double())
    acc = (hits/counts.clamp_min(1)).reshape(-1, 2, 10, 10).cpu().numpy()
    a, b = np.triu_indices(10, 1)
    return np.stack([acc[:, :, a, b], acc[:, :, b, a]], 1)


def pairs(ws, observed, n, method):
    f = method.faces(n)
    prob = np.stack([method.predict(w, f)[0] for w in ws]).reshape(-1, 2, 2, 45, n)
    weight = f.mass.reshape(2, 45, n)
    pred = (prob * weight).sum(-1) / weight.sum(-1)
    err = ((pred - observed)**2).mean((1, 3))
    var = observed.var((1, 3))
    for name, group in (("clean", slice(6)), ("noisy", slice(6, None))):
        print(n, name, "pair R2 for lower and upper tie", np.round(1 - err[group].mean(0)/var[group].mean(0), 3))


def diagnose(method):
    _, ws = bench.suite(0.002, 32)
    p = bench.truth(0.002, 32)
    for n in (1, 8):
        f = method.faces(n)
        ref = reference(ws, f, 256)
        exact = ref.mean(1) @ f.mass
        check = reference(ws[::32], f, 512).mean(1) @ f.mass
        print(f"n={n} max change on doubling resolution, first copy per base {abs(check-exact[::32]).max():.6f}")
        print("mode       conditional RMSE  projection RMSE   context RMSE   total RMSE")
        for mode in ("frozen", "secant", "mean"):
            pred = np.stack([method.predict(w, f, mode)[0] for w in ws])
            est = pred.mean(1) @ f.mass
            conditional = ((ref-pred)**2).mean((0, 1)) @ f.mass
            terms = np.stack([est-exact, exact-p, est-p])
            print(f"{mode:8} {conditional**.5:16.6f}", *(f"{v:15.6f}" for v in np.mean(terms**2, 1)**.5))
        print("signed biases by base", *NAMES)
        for label, term in zip(("projection", "context", "total"), terms):
            print(label, np.round(term.reshape(6, -1).mean(1), 5))

    all_ws = [load(name) for name in NAMES] + ws
    observed = populations(all_ws)
    for n in (1, 4, 8):
        pairs(all_ws, observed, n, method)


if __name__ == "__main__":
    diagnose(race)
