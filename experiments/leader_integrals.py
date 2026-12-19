"""Accuracy of the rank and gap integrals on two separate Gaussian perturbation panels.
Finding: research/angles/integration.md
"""

import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from az import panel
from az.estimators import flow, lattice, rank, refine
from az.field import pack
from az.model import NAMES, SAMPLE_OPS, load, noisy

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results/experiments/leader_integrals.npz"
CAPS = 900_000 << np.arange(9)
SIGMA = (0.002, 0.004)


@lru_cache(9)
def nodes(b):
    """Point control on exactly the same contexts and conditional rank intervals."""
    x, idx, _, size, factor, hi = refine.grid(1 << b)
    rng = np.random.default_rng([2144000, 1 << b])
    groups = []
    charge = refine.SETUP + refine.LINE * len(x)
    for k in range(2, 10):
        ids = np.flatnonzero(idx[:, 2] == k)
        m = len(ids)
        if not m:
            continue
        deg = 5 if k >= 8 else 2
        offsets = np.stack([rng.permutation(m) for _ in range(3 * deg)], 1).reshape(m, 3, deg)
        t = (np.arange(deg) + (offsets + 0.5) / m) / deg
        mass = size[ids, :, None]
        v = np.cumsum(mass, axis=1) - mass * (1 - t)
        sf = ndtr(-x[ids, k, None, None])
        u = -ndtri(sf - v * (sf - ndtr(-hi)))
        groups.append((k, x[ids], u, idx[ids][:, [1, 2, 0], None], mass * factor[ids, :, None] / deg))
        charge += m * (17 + 272 * (k - 1) + 10 + 3 * deg * (176 + 272 * (9 - k) + 30))
    assert charge <= CAPS[b]
    return groups


def stagger(w, b):
    first = np.stack([w.Wh @ np.minimum(0.0, w.Wi), w.Wh @ np.maximum(0.0, w.Wi)])
    score = 0.0
    for k, x, u, q, weight in nodes(b):
        h = x[:, 0, None] * first[(x[:, 0] > 0).astype(int)]
        for t in range(1, k):
            h = np.maximum(0.0, h + w.Wi * x[:, t, None]) @ w.Wh.T
        a = np.maximum(0.0, h[:, None, None, :] + u[..., None] * w.Wi)
        for t in range(k + 1, 10):
            a = np.maximum(
                0.0, (a.reshape(-1, 16) @ w.Wh.T).reshape(a.shape) + w.Wi * x[:, t, None, None, None]
            )
        p = (a.reshape(-1, 16) @ w.Wo.T).argmax(1).reshape(u.shape)
        score += np.sum((p == q) * weight)
    return score


def predict(w, method, b):
    cap = int(CAPS[b])
    if method == "refine":
        p, c = refine.estimate(w, cap)
        return [p, rank.estimate(w, cap)[0], lattice.estimate(w, cap)[0], stagger(w, b)], c
    g = flow.geometry(flow.multiplicity(cap))
    modes = [flow.PRIMARY, flow.STREAM | flow.SKIP_WATCH, flow.PRIMARY | flow.FIXED]
    a = [flow.eval_set(pack(w), *g, cap, m) for m in modes]
    return [float(v) for v, _, _ in a], int(a[0][1][0])


def reference(w, method, i, g, j):
    def hits(rng, n, b):
        count = 0
        for _ in range(n // b):
            x = rng.standard_normal((10, b))
            y, q = panel.choices(pack(w), x.T)
            count += np.sum(y == q)
        return count

    if method == "refine":
        return [hits(np.random.default_rng([2141000, g, i, j, h]), 2**21, 32768) for h in range(2)]
    rng = np.random.default_rng([2180100, i, j, g])
    return [hits(rng, 2**19, 8192) for _ in range(2)]


def verify(d, all_cases):
    for method in ("flow", "refine"):
        _, _, m, n, _ = d[method].shape
        for i, name in enumerate(NAMES):
            for g, sigma in enumerate(SIGMA):
                seed = 2180000 + i if method == "flow" else 2140000 + 10 * g + i
                models = noisy(load(name), sigma, m, seed)
                for j in range(m) if all_cases else [(7 + 31 * i + 11 * g) % m]:
                    w = models[j]
                    for b in range(n):
                        v, c = predict(w, method, b)
                        np.testing.assert_allclose(
                            v, d[method][i, g, j, b], rtol=0, atol=1.0e-6 if method == "flow" else 1.0e-10
                        )
                        assert c == d[method + "_ops"][i, g, j, b]
                    np.testing.assert_array_equal(reference(w, method, i, g, j), d[method + "_hits"][i, g, j])
            print("replayed", method, name, flush=True)


def time_counts(d):
    # Number of samples per model at observed native latency on the archived host.
    times = d["timing"].astype(float)
    n = d["counts"]
    f = times[..., 0:1] / times[..., 1:3]
    s = np.array([8, 16])
    warm = s * np.ceil(n * np.maximum(1.0, np.median(f, axis=(3, 4))) / s)
    cold = n * np.median(times[..., 3:4] / times[..., 1:3], axis=(3, 4))
    return np.concatenate([warm, cold], axis=-1)


def joint(d, loss, v):
    """Studentized max over 112 model/scale/cap cells for full-cap and warm FP64 iid."""
    t = d["timing"]
    tt = t[..., 0] / t[..., 1]
    n = d["counts"][..., 0]
    rng = np.random.default_rng(2182001)
    w = np.empty((10000, *n.shape))
    for i, g, j in np.ndindex(*n.shape):
        y = tt[i, g, j]
        ids = rng.integers(len(y), size=(len(w), len(y)))
        w[:, i, g, j] = 8 * np.ceil(n[i, g, j] * np.maximum(1.0, np.median(y[ids], axis=(1, 2))) / 8)
    counts = np.concatenate([time_counts(d)[None, ..., 0], w])
    x = np.concatenate([loss, v[..., None]], axis=3)
    m = x.shape[2]
    u = panel.bootstrap(m, 2182000) @ x.swapaxes(1, 2).reshape(6, m, -1)
    avg = u.reshape(6, len(w), 2, 5).transpose(1, 0, 2, 3)
    vals = np.concatenate([x.mean(2)[None], avg])

    def pool(a):
        return np.concatenate([a, a.mean(1, keepdims=True)], axis=1)

    e = pool(vals[..., :4])
    ref = vals[..., 4:]
    ratios = np.stack([e / pool(ref / (CAPS[:4] // SAMPLE_OPS)), e / pool(ref / counts)], axis=-1)
    sd = ratios[1:].std(0, ddof=1)
    z = abs(ratios[1:] - ratios[0]) / sd.clip(1.0e-12)
    critical = np.quantile(z.reshape(len(w), -1).max(1), 0.95)
    print(
        "joint cutoff",
        critical,
        "largest 95% upper, dense and warm64",
        (ratios[0] + critical * sd).max((0, 1, 2)),
    )


def report(d):
    for method, n, labels in [
        ("refine", 2**22, ["refined", "original", "lattice", "stagger"]),
        ("flow", 2**20, ["flow", "no recheck", "fixed gates"]),
    ]:
        p = d[method + "_hits"].sum(-1) / n
        pred = d[method]
        ops = d[method + "_ops"]
        caps = CAPS[: ops.shape[3]]
        v = p * (1 - p) * n / (n - 1)
        loss = (pred - p[..., None, None]) ** 2 - v[..., None, None] / n
        ref = v[..., None] / (caps // SAMPLE_OPS)
        print(method, "directions per base", p.shape[2], "reference samples", n)
        for g, sigma in enumerate(SIGMA):
            print("sigma", sigma)
            entries = np.stack([pred[:, g, ..., 0], ops[:, g]], axis=-1)
            panel.score(
                p[:, g].ravel(),
                n,
                entries.reshape(-1, len(caps), 2),
                caps,
                2182000 if method == "flow" else 2149000 + g,
            )
            risk = loss[:, g].mean((0, 1)) / ref[:, g].mean((0, 1))[:, None]
            for label, r in zip(labels, risk.T):
                print("pooled vs nominal iid", label, r.round(5))
            if method == "flow":
                ratios = loss[:, g, ..., 0].mean(1)[..., None]
                ref_time = v[:, g].mean(1)[:, None, None] / time_counts(d)[:, g]
                for label, r in zip(
                    ("warm64", "warm32", "cold64", "cold32"), (ratios.mean(0) / ref_time.mean(0)).T
                ):
                    print("pooled time-matched iid", label, r.round(5))
                print("worst base warm64/32 cold64/32", np.max(ratios / ref_time, axis=(0, 1)).round(5))
        if method == "flow":
            joint(d, loss[..., 0], v)


if __name__ == "__main__":
    with np.load(FILE) as data:
        panel_data = dict(data)
    if "--verify" in sys.argv or "--verify-all" in sys.argv:
        verify(panel_data, "--verify-all" in sys.argv)
    else:
        report(panel_data)
