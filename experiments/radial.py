"""Measure how much integrating radial scale adds to the conditional comparison.
Finding: research/angles/rank.md
"""

import sys
from pathlib import Path

import numpy as np
from scipy.special import gamma, ndtr, roots_legendre, stdtr

from az import field, panel
from az.estimators import refine
from az.model import SAMPLE_OPS
from experiments import conditional_integral as ci
from experiments import gap_lines

FILE = Path(__file__).resolve().parents[1] / "results/experiments/radial.npz"
START = 8
KINDS = ("raw", "joint")
HISTORY = np.array(ci.LEVELS)[:, None] * ci.R
BUDGET = np.array(ci.LEVELS)[:, None] * ci.BUDGET


def check_radius(w, z, idx, mass):
    """Independently integrate the ordinary Gaussian sweep against the nine-input radius."""
    t, w0 = roots_legendre(56)
    r = 6 * (1 + t)
    weights = 6 * w0 * r**8 * np.exp(-r * r / 2) / (2**3.5 * gamma(4.5))
    lo = z[np.arange(len(z)), idx[:, 2]]
    q = ndtr(-r * lo[:, None]) * weights
    den = q.sum(1)
    np.testing.assert_allclose(den, stdtr(9, -3 * lo), rtol=0, atol=1e-13)
    y = (z[:, None] * r[None, :, None]).reshape(-1, 10)
    u = refine.sweep(w, y, np.repeat(idx, len(r), axis=0), 14.0)
    p = np.einsum("nk,nka->na", q, u[:, :3].reshape(len(z), -1, 3)) / den[:, None]
    full = refine.sweep(w, z, idx, 32.0, angular=True)
    np.testing.assert_allclose(p, full[:, :3], rtol=0, atol=1e-10)
    assert (np.abs(mass - p) < stdtr(9, -15) / den[:, None] + 1e-10).all()


def evaluate(pair, b, n, j, rep, audit=False):
    rng = np.random.default_rng([5210020 + j, b, n, rep])
    x, idx, _ = ci.histories(n, KINDS[j], rng, top=1.0)
    radius = np.sqrt((x * x).sum(1) - x[np.arange(len(x)), idx[:, 2]] ** 2)
    z = x / radius[:, None]
    out = []
    for row in pair:
        w = field.unpack(row, 16, 10)
        g = refine.sweep(w, x, idx, 8.0)
        a = refine.sweep(w, z, idx, 5.0, angular=True)
        if audit:
            check_radius(w, z[:128], idx[:128], a[:128, :3])
        assert np.all(g[:, 3] > 0) and np.all(a[:, 3] > 0)
        v = np.stack([o[:, :3].sum(1) for o in (g, a)])
        work = np.stack(
            [
                refine.SETUP + (ci.HISTORY_COST + extra) * len(x) + o[:, 3].cumsum()
                for o, extra in [(g, 0), (a, 40)]
            ]
        )
        used = (work <= n * ci.BUDGET).sum(1)
        assert used.min() > 0
        out.append(
            [
                *v.mean(1),
                *v.var(1),
                ((v[0] - v[1]) ** 2).mean(),
                *[s[:u].mean() for s, u in zip(v, used)],
                *(work[:, -1] / (n * ci.BUDGET)),
                *(used / len(x)),
                np.mean((v[0] - v[1]) * v[1]),
                g[:, 5].mean(),
                a[:, 5].mean(),
            ]
        )
    return np.array(out)


def verify(raw, full):
    w = panel.terminals()
    pairs = np.stack([gap_lines.perturbed(w, 2, i) for i in range(2)], axis=1)
    for i in range(len(raw)) if full else [0, len(raw) - 1]:
        for j in range(len(KINDS)):
            for r in range(ci.REPS if full else 1):
                for k, n in enumerate(ci.LEVELS):
                    got = evaluate(pairs[i + START], i + START, n, j, r, i == r == k == 0)
                    np.testing.assert_allclose(raw[i, j, r, k], got, atol=1e-10, rtol=0)
        print("verified", 2160000 + START + i, flush=True)


def statistics(raw):
    with np.load(gap_lines.FILE) as z:
        p = z["hits"][2, :, START:].sum(-1).T / gap_lines.N
    p = p[:, None, None, None, :]
    v = p * (1 - p) * gap_lines.N / (gap_lines.N - 1)
    loss = (raw[..., [0, 1, 5, 6]] - p[..., None]) ** 2 - v[..., None] / gap_lines.N
    iid = v / (BUDGET // SAMPLE_OPS)
    paid = np.minimum(1.0, raw[..., 7:9])
    spent = v[..., None] / np.floor(paid * BUDGET[..., None] / SAMPLE_OPS)
    d = raw[..., 0] - raw[..., 1]
    r = np.stack(
        (
            raw[..., 4] / HISTORY,
            raw[..., 11],
            np.broadcast_to(iid, d.shape),
            d * d,
            2 * d * (raw[..., 1] - p),
        ),
        axis=-1,
    )
    return np.concatenate((loss, r, spent), axis=-1).mean(2)


def project(x):
    iid = x[..., 6:7]
    y = x[..., :5] / iid
    return np.concatenate(
        (
            y,
            x[..., 5:6],
            y[..., 0:1] - y[..., 1:2],
            y[..., 2:3] - y[..., 3:4],
            x[..., 2:4] / x[..., 9:11],
            x[..., 7:9] / iid,
        ),
        axis=-1,
    )


def first(x):
    gains = x[..., 6].mean((-2, -1))
    return np.concatenate(
        (x[..., 4:6].reshape(*x.shape[:-4], -1), gains[..., 0:1], gains[..., 0:1] - gains[..., 1:2]), axis=-1
    )


def second(x):
    return x[..., 1, :, :, :][..., [3, 7]].reshape(*x.shape[:-4], -1)


def bands(obs, sims, select):
    t = select(obs)
    s = select(sims)
    sd = s.std(axis=0, ddof=1)
    q = np.quantile(np.amax(np.abs((s - t) / sd), axis=1), 0.95)
    return np.stack([t, t - q * sd, t + q * sd], axis=-1)


def show(x):
    return " ".join(f"{a:.5f}[{l:.5f},{h:.5f}]" for a, l, h in x)


def score(raw):
    a = statistics(raw)
    n = len(a)
    obs = project(a.mean(0))
    np.testing.assert_allclose(obs[..., 6], obs[..., 10:12].sum(-1), atol=1e-13)
    r = np.random.default_rng(5210043).multinomial(n, np.full(n, 1 / n), 20000) / n
    sims = project((r @ a.reshape(n, -1)).reshape(len(r), *a.shape[1:]))
    band = bands(obs, sims, first)
    p1 = band[:-2].reshape(2, 4, 2, 2, 3)
    final = bands(obs, sims, second).reshape(4, 2, 2, 3)
    print(
        n,
        "familiar starts, 4 layouts/start, 2 scales, arithmetic ratios. Joint 95% bands within each family.",
    )
    print("G integrates one input. A integrates its ratio to the remaining norm.")
    print(
        "Rule n sigma full G A capped G A line reduction calibration full gain capped gain spent G A D² cross"
    )
    for d, kind in enumerate(KINDS):
        for i, m in enumerate(ci.LEVELS):
            for s, sigma in enumerate(gap_lines.SCALES):
                print(kind, m, sigma, " ".join(f"{x:.5f}" for x in obs[d, i, s]))
        sel = raw[:, d].reshape(-1, 14)
        print("Mean budget fraction, stops, minimum completion, mean gate roots for G and A")
        print(
            np.minimum(1, sel[:, 7:9]).mean(0),
            (sel[:, 9:11] < 1).sum(0),
            sel[:, 9:11].min(0),
            sel[:, 12:].mean(0),
        )
    print("First family")
    for d, kind in enumerate(KINDS):
        for s, sigma in enumerate(gap_lines.SCALES):
            print(kind, sigma, "line reduction", show(p1[d, :, s, 0]))
            print(kind, sigma, "E[(G-A)A]", show(p1[d, :, s, 1]))
    print("Raw gain, raw gain minus joint", show(band[-2:]))
    print("Second family")
    for s, sigma in enumerate(gap_lines.SCALES):
        print(sigma, "capped A", show(final[:, s, 0]))
        print(sigma, "capped G−A", show(final[:, s, 1]))


if __name__ == "__main__":
    with np.load(FILE) as z:
        raw = z["measure"]
    assert raw.shape == (192 - START, 2, ci.REPS, 4, 2, 14)
    if "--verify" in sys.argv or "--verify-all" in sys.argv:
        verify(raw, "--verify-all" in sys.argv)
    score(raw)
