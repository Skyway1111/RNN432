"""Test whether a correct last-input comparison suffices to select the right answer.
Finding: research/findings/training.md
"""

import sys
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from az import evidence, field, panel

FILE = Path(__file__).resolve().parents[1] / "results/experiments/quartet.npz"
BASIS = np.array([[1, 1, 1, 1], [1, 1, -1, -1], [1, -1, 1, -1]])
EFFECT = BASIS * np.array([1, -1, -1, 1])
AGES = [2**s for s in range(12, 21)]
N = 8192
START = 16
PRIMARY = (2, 4, 8)
SEEDS = (5211100, 5211400)


def weights():
    with evidence.arrays("pulse-growth", "ordinary") as z:
        selected = np.searchsorted(z["steps"], AGES)
        np.testing.assert_array_equal(z["steps"][selected], AGES)
        return np.concatenate((z["earlier"], z["W"][:, None]), 1)[:, selected].astype(float)


def prefixes(seed, n):
    """Swap the top two of nine values. Pair each order with the same high and low arrival."""
    rng = np.random.default_rng(seed)
    p = rng.normal(size=(n, 9))
    b, a = p.argsort(1)[:, -2:].T
    r = np.arange(n)
    m = p[r, a]
    s = p[r, b]
    high = ndtr(-m)
    low = ndtr(s)
    w = np.minimum(high, low)
    x = np.c_[-ndtri(rng.random(n) * high), ndtri(rng.random(n) * low)]
    assert (x[:, 0] > m).all() and (x[:, 1] < s).all()
    q = p.copy()
    q[r, a], q[r, b] = s, m
    return np.stack((p, q), axis=1), x, a, b, w / w.sum()


def drives(A, R, p):
    """Final recurrent drives after each order of the earlier leaders."""
    n = len(p)
    h = np.zeros((2 * n, 16))
    for y in p.reshape(-1, 9).T:
        h = np.maximum(0.0, h @ R.T + y[:, None] * A)
    return (h @ R.T).reshape(n, 2, 16)


def decompose(theta, data, check=False):
    """Separate the old-pair interaction from the margins it must overcome."""
    p, x, a, b, w = data
    n = len(p)
    A, R, O = field.unpack(theta, 16, 10)
    base = drives(A, R, p)
    f = np.maximum(0.0, base[:, :, None, :] + x[:, None, :, None] * A)
    out = f @ O.T
    rms = out.var(-1).mean((1, 2)) ** 0.5
    r = np.arange(n)
    za = out[r, :, :, a]
    zb = out[r, :, :, b]
    signs = np.array([[1, -1], [-1, 1]])
    rel = signs * (za - zb)
    y = np.where(signs > 0, za, zb)
    wins = out.argmax(-1)
    lab = np.where(signs > 0, a[:, None, None], b[:, None, None])
    out[r, :, :, a] = -np.inf
    out[r, :, :, b] = -np.inf
    outsider = out.max(-1)
    d = rel.mean((1, 2))
    pmin = rel.min((1, 2))
    bmin = (y - outsider).min((1, 2)) * 2
    tp = d - pmin
    tb = d - bmin
    t = np.maximum(tp, tb)
    # A unit contributes only on the overlap of its two ranges of recurrent drive and input threshold.
    signal = (base[:, 0] - base[:, 1]) * np.sign(A)
    u = (O[a] - O[b]) * signal / 4.0
    cut = -x[:, :, None] * A
    right = np.minimum(base.max(1), cut.max(1))
    left = np.maximum(base.min(1), cut.min(1))
    span = np.maximum(0.0, right - left)
    k = np.divide(span, abs(signal), out=np.zeros_like(signal), where=signal != 0)
    exact = np.sum((O[a] - O[b]) * np.sign(signal) * span, 1) / 4
    tau = 1e-11 * np.maximum(rms, abs(d))
    zeros = np.stack([exact > tau, exact >= -tau, exact == 0, np.all(span == 0, axis=-1), d > 0], -1)
    if check:
        inputs = np.concatenate(
            [np.repeat(p[:, :, None], 2, axis=2), np.repeat(x[:, None, :, None], 2, axis=1)], -1
        )
        pred, truth = panel.choices(theta, inputs.reshape(-1, 10))
        np.testing.assert_array_equal(pred, wins.reshape(-1))
        np.testing.assert_array_equal(truth, lab.reshape(-1))
        np.testing.assert_allclose((u * k).sum(1), d, atol=1e-10, rtol=1e-11)
        assert (tp >= -1e-12).all()
        assert (k >= 0).all() and (k <= 1 + 1e-12).all()
        assert ((np.all(wins == lab, axis=(1, 2)) == (d > t)) | (d == t)).all()
    cap = np.abs(u).sum(1)
    metrics = np.stack(
        [
            exact > 0,
            pmin > 0,
            (wins == lab).all((1, 2)),
            (wins == lab).mean((1, 2)),
            bmin <= pmin,
            d == t,
            cap == 0,
        ],
        1,
    )
    scale = np.stack([cap, rms, np.full(n, np.sqrt(w @ (rms * rms))), np.ones(n)], 1)
    scale[scale == 0] = 1.0
    pair = (za - zb).reshape(n, 4)
    nuisance = pair @ BASIS.T / 4.0
    extra = np.maximum(0.0, 2 * outsider - za - zb).reshape(n, 4)
    if check:
        np.testing.assert_allclose(t, (extra - nuisance @ EFFECT).max(1), rtol=1e-11, atol=1e-10)
    return np.stack([d, tp, tb], 1), scale, u, k, metrics, np.c_[d, nuisance, extra], zeros


def swap_scores(Y, wt, S):
    # Return the gain and both direct effects, with threshold held successively at either state.
    t = Y[:, :, 1:].max(-1)
    d = Y[:, :, 0]
    D = d[:, :, None] / S
    T = t[:, :, None] / S

    def z(i, j):
        return wt @ (D[i] > T[j])

    end = z(2, 2)
    vals = []
    for i in range(2):
        base = z(i, i)
        afterD = z(2, i)
        afterT = z(i, 2)
        vals.append(
            np.stack([end - base, 0.5 * (afterD - base + end - afterT), afterD - base, end - afterT], 0)
        )
    return np.array(vals)


def measure(ws, i, n, seed, check=True):
    sample = prefixes(seed + i, n)
    cal = prefixes(5211700 + i, n // 2)
    w = sample[-1]
    perm = np.random.default_rng([5211941, seed, i]).permutation(n)
    draw = np.random.default_rng([5211942, seed, i]).choice(n, size=n, p=w)
    terms = []
    scales = []
    coef = []
    summary = []
    for j, theta in enumerate(ws[i]):
        y, s, u, k, m, a, cert = decompose(theta, sample, check)
        if j in PRIMARY:
            terms.append(y)
            scales.append(s)
            coef.append(a)
        d, p, b = y.T
        t = np.maximum(p, b)
        c = s[:, 0]
        rows = [d / c, t / c, u.sum(1) / c, d / s[:, 1], t / s[:, 1]]
        if j == PRIMARY[-1]:
            mu = cal[-1] @ decompose(theta, cal, check)[3]
            shift = np.stack(
                [u @ mu, (u * k[perm]).sum(1), (u * k[draw]).sum(1), u.sum(1), u.sum(1) * mu.mean()], 1
            )
            replay = w @ (shift > t[:, None])
            byrow = w @ (np.abs((shift > t[:, None]) != (d > t)[:, None]))
        summary.append(
            w @ np.column_stack([m, *rows, a[:, 1:4] / s[:, 1:2], a[:, 4:].mean(1) / s[:, 1], cert])
        )
    # The five-way diagnostic uses only the primary panel.
    z = np.stack(scales)
    values = (np.stack(summary), swap_scores(np.stack(terms), w, z), np.stack([replay, byrow]))
    if seed == SEEDS[0]:
        c = np.stack(coef)
        phi = np.array([[split(c, z, w, b, k) for k in range(4)] for b in range(2)])
        return (*values, phi)
    return values


BITS = (np.arange(32)[:, None] >> np.arange(5)) & 1


def split(coef, scales, w, base, norm):
    """Average marginal gains over the 120 orders of exchanging five effects."""
    x = coef[base] / scales[base, :, norm : 1 + norm]
    y = coef[2] / scales[2, :, norm : 1 + norm]
    values = []
    for d, m, s, t, u in BITS:
        a = x[:, 0] if not d else y[:, 0]
        p0 = x[:, 1] if not m else y[:, 1]
        p1 = x[:, 2] if not s else y[:, 2]
        p2 = x[:, 3] if not t else y[:, 3]
        j = x[:, 4:] if not u else y[:, 4:]
        pp = p0 + p1
        pm = p0 - p1
        ok = (
            (a + pp + p2 > j[:, 0])
            & (a - pp + p2 > j[:, 1])
            & (a - pm - p2 > j[:, 2])
            & (a + pm - p2 > j[:, 3])
        )
        values.append(w @ ok)
    v = np.array(values)
    phi = []
    for i in range(5):
        old = np.where(BITS[:, i] == 0)[0]
        wts = np.array([1 / (5 * comb(4, p)) for p in BITS[old].sum(1)])
        phi.append(wts @ (v[old + (1 << i)] - v[old]))
    delta = v[-1] - v[0]
    np.testing.assert_allclose(np.sum(phi), delta, rtol=0, atol=2e-14)
    return np.array([v[0], v[-1], *phi, v[1] - v[0], v[31] - v[30]])


def verify(z, full):
    ws = weights()
    for i in range(START, len(ws)) if full else (START, len(ws) - 1):
        for j, seed in enumerate(SEEDS):
            observed = measure(ws, i, N, seed)
            for key, v in zip(("stats", "swap", "gates", "phi"), observed):
                want = z[key][i - START] if key == "phi" else z[key][j, i - START]
                np.testing.assert_allclose(v, want, atol=1e-11, rtol=0)
        print("verified", 2160000 + i, flush=True)


def summary(x):
    b = x[..., :3]
    g = x[..., 3:11].reshape(*x.shape[:-1], 2, 4)
    lead = g[..., 1:] / g[..., :1]
    return np.concatenate([b, lead.reshape(*x.shape[:-1], -1), x[..., 11:]], axis=-1)


def report(key, s, swap, v):
    n = len(s)
    print("cohort", key, "starts", n, "seeds", 2160000 + START, "..", 2160000 + START + n - 1)
    print(
        "Age, positive interaction, four pair wins, four full wins, individual wins, outsider binds, zero overlap"
    )
    print(np.c_[AGES, s.mean(0)[:, [0, 1, 2, 3, 4, 19]]].round(6))
    print("Age, interaction D and threshold T per capacity and quartet RMS, near-zero sign ambiguity")
    print(np.c_[AGES, s.mean(0)[:, [7, 8, 10, 11]], (s[..., 17] - s[..., 16]).mean(0)].round(6))
    print("Largest mean sign difference between direct logit subtraction and stable gate overlap")
    print(abs(s[..., 0] - s[..., 20]).mean(0).max().round(6))
    print("Ties at the winning threshold and zero capacity by age")
    print(s[..., 5:7].mean(0))
    print(
        "Terminal four wins and fraction changed with unit mean, permutation, weighted redraw, all open, global mean"
    )
    print(v.mean(0).round(6))
    np.testing.assert_allclose(swap[:, :, 0], np.broadcast_to(swap[:, :, 0, :1], (n, 2, 4)), atol=1e-12)
    print(
        "Gain and contribution from D averaged, first, last. Columns capacity, quartet RMS, pooled RMS, raw"
    )
    print(swap.mean(0).round(5))
    print("direct shares per mean", (swap.mean(0)[:, 1] / swap.mean(0)[:, 0]).round(5))
    print("Starts with positive gain and D less than half the gain")
    print(((swap[:, :, 1] < 0.5 * swap[:, :, 0]) & (swap[:, :, 0] > 0)).sum(0))
    x = np.column_stack(
        (
            s[:, 2, 0],
            s[:, 2, 2],
            s[:, 8, 2] - s[:, 2, 2],
            np.concatenate((swap[:, :, 0, :1], swap[:, :, 1, :3]), 2).reshape(n, -1),
            s[:, 8, 2] - v[:, 0, 0],
            v[:, 0, 0] - v[:, 0, 1],
        )
    )
    r = np.random.default_rng(5211900).multinomial(n, [1 / n] * n, 20000) / n
    estimate = summary(x.mean(0))
    b = summary(r @ x)
    sd = b.std(0, ddof=1)
    q = np.quantile(np.max(np.abs((b - estimate) / sd), axis=1), 0.95)
    print("Joint 95% bands over eleven predictions. Multiplier", q)
    print(
        "Warmup sign, four wins, gain, three D shares per age, mean gate loss and additional permutation loss"
    )
    intervals = np.stack((estimate, estimate - q * sd, estimate + q * sd), axis=-1)
    print(intervals.round(6))
    print("Sign >.85, four <.25, gain >.3, shares <.5 or .25, mean loss within .05, extra loss >.01")
    _, lo, hi = intervals.T
    print(
        lo[0] > 0.85,
        hi[1] < 0.25,
        lo[2] > 0.30,
        hi[3:6] < 0.50,
        hi[6:9] < 0.25,
        (lo[9] > -0.05 and hi[9] < 0.05),
        lo[10] > 0.01,
    )


if __name__ == "__main__":
    with np.load(FILE) as archive:
        z = dict(archive)
    if "--verify" in sys.argv or "--verify-all" in sys.argv:
        verify(z, "--verify-all" in sys.argv)
    for i, key in enumerate(("primary", "replication")):
        report(key, z["stats"][i], z["swap"][i], z["gates"][i])
    phi = z["phi"].mean(0)
    print("Exploratory five-way split from 16384 and 65536, primary panel")
    print("Start, terminal, interaction, position, order, high, outsiders, interaction first, last")
    print(phi.round(6))
