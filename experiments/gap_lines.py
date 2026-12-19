"""Estimate absolute accuracy on a panel of ordinary terminal weights.
Finding: research/angles/lines.md
"""

import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from az import panel
from az.estimators import flow, lattice, line, refine
from az.field import unpack
from az.model import SAMPLE_OPS

FILE = Path(__file__).resolve().parents[1] / "results/experiments/gap_lines.npz"
CAPS = line.CAPS
N = 2**22
SCALES = (0.002, 0.004)


def perturbed(w, j, s):
    noise = [np.random.default_rng([2350000, i, j]).standard_normal(432) for i in range(len(w))]
    return w + SCALES[s] * np.stack(noise)


def reference(w, j, s, i):
    out = np.zeros(2, np.int32)
    for half in range(2):
        rng = np.random.default_rng([2351000, 1 + 2 * j + s, i, half])
        for _ in range(N // 65536):
            pred, true = panel.choices(w, rng.standard_normal((10, 32768)).T)
            out[half] += np.sum(pred == true)
    return out


def points(k):
    """Use all affordable stratified point evaluations on the same lines."""
    g, cap = line.geometry(k), int(CAPS[k])
    a, b, c, up = g[:, 10:14].astype(int).T
    side = np.arange(2 * len(g))
    h = side // 2
    q = np.where(side % 2, b[h], a[h])
    p = np.where(up[h], np.where(side % 2, a[h], b[h]), c[h])
    n = (cap - 272 - 850 * len(g)) // 2408
    rng = np.random.default_rng([2352100, k])
    reps = np.full(len(q), n // len(q))
    reps[rng.permutation(len(q))[: n % len(q)]] += 1
    j = np.repeat(side, reps)
    index = np.arange(n) - np.repeat(np.cumsum(reps) - reps, reps)
    u = np.empty(n)
    for count in np.unique(reps):
        for r in range(count):
            ids = (reps[j] == count) & (index == r)
            u[ids] = (r + (rng.permutation(ids.sum()) + 0.5) / ids.sum()) / count
    x = g[h[j], :10].astype(float)
    i = np.arange(n)
    z = (2 * x[i, p[j]] + x[i, q[j]]) / np.sqrt(5)
    t = (-ndtri(u * ndtr(-z)) - z) / np.sqrt(5)
    x[i, p[j]] += 2 * t
    x[i, q[j]] += t
    mass = g[h[j], 27].astype(float) / g[:, 27].sum(dtype=float) / 2 / reps[j]
    return x, mass, 272 + 850 * len(g) + 2408 * n


def sampled(w, x, mass):
    y, q = panel.choices(w, np.pad(x, ((0, -len(x) % 32), (0, 0))))
    return (y[:, : len(x)] == q[: len(x)]) @ mass


def compare(w, k):
    b = int(CAPS[k])
    y, c, _ = line.eval_set(w, k)
    prior, cost, _ = flow.eval_set(w, *flow.geometry(flow.multiplicity(b)), b)
    rank = np.array([refine.estimate(unpack(v, 16, 10), b) for v in w])
    x, wt, paid = points(k)
    pts = sampled(w, x, wt)
    grid = (
        lattice.inputs(*lattice.strata(b, 3000))
        if b // 3000 >= 720
        else lattice.latin_inputs(b // 3000 // 90)
    )
    u = grid[0].cpu().numpy()
    lat = sampled(w, u, np.full(len(u), 1 / len(u)))
    results = np.column_stack((y, prior, rank[:, 0], pts, lat))
    prices = np.column_stack(
        (c[:, 0], cost[:, 0], rank[:, 1], np.full(len(w), paid), np.full(len(w), 3000 * len(u)))
    )
    return results, prices, c[:, 1]


def replay(d, full):
    w = panel.terminals()
    if not full:
        w = w[:2]
    for j in range(4 if full else 1):
        for s in range(2):
            v = perturbed(w, j, s)
            for k in range(9):
                pred, cost, done = compare(v, k)
                key = j, s, slice(None, len(w)), k
                np.testing.assert_allclose(pred, d["pred"][key], rtol=0.0, atol=1.0e-6)
                np.testing.assert_array_equal(cost, d["cost"][key])
                np.testing.assert_array_equal(done, d["completed"][key])
            for i, a in enumerate(v):
                np.testing.assert_array_equal(reference(a, j, s, i), d["hits"][j, s, i])
            print("replayed", j, SCALES[s], len(w), flush=True)


def score(d):
    truth = d["hits"].sum(-1)[..., None, None] / N
    variance = truth * (1 - truth) * N / (N - 1)
    losses = ((d["pred"] - truth) ** 2 - variance / N).mean(0)
    iid = (variance / (CAPS[:, None] // SAMPLE_OPS)).mean(0)
    ns = d["ns"].astype(float)
    paid = 16 * np.ceil(np.median(ns[..., :1] * d["price"] / ns[..., 1:], axis=-2) / 16)
    warm = (variance / paid).mean(0)
    prices = d["cost"]
    assert (prices > 0).all() and (prices <= CAPS[:, None]).all()
    reps = np.random.default_rng(2357000).multinomial(192, np.full(192, 1 / 192), size=10000) / 192
    print("Four paired directions per network and noise level. Reference rows per copy", N)
    print("Median warm microseconds by budget", np.median(ns[..., 0], axis=(0, 1, 2, 4)) / 1e3)
    for s, sigma in enumerate(SCALES):
        print("Noise", sigma, "pointwise 95% intervals over 192 starts")
        a = losses[s]
        print("Full-cap MSE/iid at each level for line, flow, refine, stratified points and lattice")
        print(np.round(a.mean(0) / iid[s].mean(0), 5))
        print("Mean charged work, max work, percent of planned lines reached")
        print(
            np.column_stack(
                [
                    prices[:, s, :, :, 0].mean((0, 1)),
                    prices[:, s, :, :, 0].max((0, 1)),
                    d["completed"][:, s].mean((0, 1)) * 100 / (45 * np.array(line.MULT)),
                ]
            ).round(2)
        )
        rivals = np.concatenate([iid[s], warm[s], a[:, :, 1:]], -1)
        ci = (reps @ a[:, :, 0])[:, :, None] / (reps @ rivals.reshape(192, -1)).reshape(len(reps), 9, -1)
        lower, upper = panel.interval(ci)
        ratio = a.mean(0)[:, :1] / rivals.mean(0)
        for i, label in enumerate(("iid", "FP64", "FP32", "flow", "refine", "stratified", "lattice")):
            print(
                "line /",
                label,
                " ".join(
                    f"{r:.4f} [{l:.4f},{u:.4f}]" for r, l, u in zip(ratio[:, i], lower[:, i], upper[:, i])
                ),
            )


if __name__ == "__main__":
    with np.load(FILE) as raw:
        values = dict(raw)
    if len(sys.argv) > 1:
        replay(values, sys.argv[1] == "--full")
    score(values)
