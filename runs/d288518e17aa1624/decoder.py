"""Gate exchange and fixed prefix maps. All fitting uses independent generated inputs."""
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

from az import evidence

ROOT = Path(__file__).resolve().parent
GROUPS = (slice(0, 176), slice(176, 304))
SEEDS = (5510000, 5511000)


def rng(seed, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed, spawn_key=(stream,))))


def models():
    """Use just W and F from the familiar ordinary cohorts."""
    with evidence.arrays("pulse-growth", "ordinary") as a:
        w, f = np.searchsorted(a["steps"], [16384, 1048576])
        np.testing.assert_array_equal(a["steps"][[w, f]], [16384, 1048576])
        x = np.stack((a["earlier"][16:, w], a["W"][16:]), 1)
    with evidence.arrays("paired-ranks", "prefix") as b, evidence.arrays("paired-ranks", "late_end") as c:
        w = list(b["ages"]).index(16384)
        n = list(c["arms"]).index("N")
        np.testing.assert_array_equal(b["state"][:, -1, 0], c["w"][:128, n, 0])
        y = np.stack((b["state"][:, w, 0], c["w"][:128, n, -1]), 1)
    assert x.shape == (176, 2, 432) and y.shape == (128, 2, 432)
    return np.vstack((x, y)).astype(float)


def network(weights):
    return weights[:16], weights[16:272].reshape(16, 16), weights[272:].reshape(10, 16)


def state(w, p):
    a, r, _ = w
    h = np.zeros((len(p), len(a)))
    for x in p.T:
        h = (x[:, None] * a + h @ r.T).clip(min=0)
    return h


def pulse(w):
    a, r, o = w
    h = a.clip(min=0)
    rr = []
    for _ in range(len(o) - 1):
        d = r @ h
        rr.append(d)
        h = d.clip(min=0)
    gamma = np.divide(-np.array(rr), a, out=np.full_like(rr, np.inf), where=a != 0)
    return np.mean((gamma - 1) ** 2, 0).argmin()


def rank_pair(p):
    i = np.arange(len(p))
    b, a = np.argsort(p, 1)[:, -2:].T
    m, s = p[i, a], p[i, b]
    t = p.copy()
    t[i, a], t[i, b] = s, m
    return t, a, b, m, s


def pair_draw(g, m, s):
    u, v = g.random((2, len(m)))
    return np.column_stack((-ndtri(u * ndtr(-m)), ndtri(v * ndtr(s))))


def quartets(g, n, length):
    # A maximum Y moved to the last slot has density proportional to 1{Y>M}.
    # Keep Y>−S as well. Use Y or −Y on the tail of smaller probability.
    chunks, left = [], n
    while left:
        z = g.standard_normal((left + 32, length))
        rows, j = np.arange(len(z)), z.argmax(1)
        z[rows, j], z[:, -1] = z[:, -1].copy(), z[rows, j]
        take = -z[:, -1] < np.partition(z[:, :-1], -2)[:, -2]
        chunks.append(z[take][:left])
        left -= len(chunks[-1])
    z = np.vstack(chunks)
    p, y = z[:, :-1], z[:, -1]
    t, a, b, m, s = rank_pair(p)
    x = pair_draw(g, m, s)
    high = m >= -s
    x[high, 0], x[~high, 1] = y[high], -y[~high]
    assert np.all((x[:, 0] > m) & (x[:, 1] < s))
    return p, t, a, b, x, pair_draw(g, m, s)


def slopes(w, data):
    p, t, a, b, x, xr = data
    u, r, o = w
    dp = state(w, p) @ r.T
    dt = state(w, t) @ r.T
    dr = dp - dt
    c = dr * (o[a] - o[b])
    extra = np.column_stack([x, xr])[:, :, None] * u
    lp, lt = dp[:, None] + extra, dt[:, None] + extra
    mid = (lp + lt > 0).astype(float)
    # Evaluate the ratio only across a straddled hinge to avoid tiny-denominator cancellation.
    both = (lp > 0) == (lt > 0)
    q = np.divide(lp.clip(min=0) - lt.clip(min=0), dr[:, None], out=mid.copy(),
                  where=~both & (dr[:, None] != 0)).clip(0, 1)
    k = min(32, len(p))
    i = np.arange(k)
    gap = (lp[:k].clip(min=0) @ o.T) - (lt[:k].clip(min=0) @ o.T)
    np.testing.assert_allclose(np.einsum("ik,ijk->ij", c[:k], q[:k]),
                               gap[i, :, a[:k]] - gap[i, :, b[:k]], atol=3e-10, rtol=1e-10)
    return c, q[:, :2], q[:, 2:], mid[:, :2]


def templates(w):
    # One fixed, weight-only pair of projections. No sampled states.
    k = len(w[2]) - 1
    i, j = np.triu_indices(k, 1)
    a = np.eye(k)[i]
    b = np.eye(k)[j]
    ends = np.tile([1.5, 0.], (len(i), 1))
    return slopes(w, (a + .5 * b, b + .5 * a, i, j, ends, ends))[1].mean(0)


def signs(a):
    return np.stack((a > 0, a < 0)).astype(float)


ORDER = ("F", "donor", "mean", "template", "mid", "redraw", "sign", "odds", "half", "opposite",
         "W", "WcFq", "FcWq")
ORDSTAT = ("correct", "lost", "fixed", "disagree", "tie", "both_correct")


def exchange(warm, final, test, donor, template):
    c, q, extra, mid = slopes(final, test)
    cw, qw, *_ = slopes(warm, test)
    q0 = donor.mean(0, keepdims=True)
    rows = []
    for v, gate in [
        (c, q), (c, donor), (c, q0), (c, template), (c, mid), (c, extra), (c, signs(final[0])),
        (c, (q0 + q0[:, ::-1]) / 2), (c, .5), (c, q0[:, ::-1]), (cw, qw), (cw, q), (c, qw),
    ]:
        y = (v[:, None] * gate).sum(-1) * [1, -1]
        hit = y > 0
        if not rows:
            native = hit
        rows.append(np.stack([hit, native & ~hit, hit & ~native, hit != native, y == 0,
                              np.broadcast_to(hit.all(1)[:, None], hit.shape)], -1).sum(0))
    assert len(ORDER) == len(rows)
    return np.array(rows)


class Batch:
    """Test labels and rank strata are never features of the pulse projections."""
    def __init__(self, w, x, detector):
        a, r, o = w
        self.x = x[:, -1:]
        self.h = state(w, x[:, :-1])
        self.f = np.column_stack((self.h, self.x))
        self.r = self.h @ r.T
        self.d = self.r + self.x * a
        self.u = self.d.clip(min=0)
        self.z = self.u @ o.T
        self.win = self.z.argmax(1)
        self.earlier = self.z[:, :-1].argmax(1)
        self.mode = (self.d[:, detector] * a[detector] <= 0).astype(int)
        self.label = x.argsort(1)[:, -2]
        self.rank = np.minimum((x[:, :-1] > self.x).sum(1), 2)
        self.record = np.minimum(self.rank, 1)


def regression(f, u):
    # Feature RMS normalization makes the least-norm fallback invariant to unit scaling.
    scale = (f ** 2).mean(0) ** .5
    scale[scale == 0] = 1
    return np.linalg.lstsq(f / scale, u, rcond=1.e-11)[0] / scale[:, None]


def maps(cal, data, mode, test, n):
    ans = np.empty_like(data.u)
    fit = np.empty_like(cal.u)
    for j in range(n):
        train = mode == j
        beta = regression(cal.f[train], cal.u[train]) if train.any() else regression(cal.f, cal.u)
        fit[train] = cal.f[train] @ beta
        ans[test == j] = data.f[test == j] @ beta
    return fit, ans


def conditional(u, s, n):
    return np.array([u[s == k].mean(0) if np.any(s == k) else u.mean(0) for k in range(n)])


DEC = ("native", "mean", "template", "donor", "sign", "odds", "half", "prior", "no_x", "opposite",
       "gate_freq", "binary", "energy", "pooled", "pulse", "oracle_mean", "oracle2", "oracle3",
       "oracle_label", "earlier_oracle", "restore", "anti", "uniform", "scale", "k2", "k4", "k8")
DSTAT = ("mass", "task", "agree", "wrong", "same_wrong", "fix", "break", "earlier", "last_gate")
BANDS = ("all", "high", "middle", "low")
EDIT = ("pulse", "mean", "template", "pooled", "local", "half", "actual")
ESTAT = ("pred_switch", "switch", "exact_chg", "agree", "loss", "gain", "correct_loss", "correct_gain")


def counts(data, z):
    p = z.argmax(1)
    native, label = data.win, data.label
    wrong, ok, same = native != label, p == label, p == native
    end = z.shape[1] - 1
    field = np.array((np.ones(len(p), bool), ok, same, wrong, wrong & same, wrong & ok, ~wrong & ~ok,
                      z[:, :-1].argmax(1) == data.earlier, (native == end) == (p == end)))
    rates = np.array([np.bincount(data.rank, y, minlength=3) for y in field]).T
    return np.vstack([rates.sum(0), rates])


def edit_scores(data, z, target):
    y = data.win
    pred = z.argmax(1)
    truth = data.label
    actual_loss, actual_gain = (y == truth) & (target != truth), (y != truth) & (target == truth)
    return np.array([np.sum(v) for v in (
        pred != y, target != y, (target != y) & (pred == target), pred == target, actual_loss,
        actual_gain, actual_loss & (pred == target), actual_gain & (pred == target))])


def decisions(w, calibration, test, donor, template):
    a, r, o = w
    j = pulse(w)
    cal, data = (Batch(w, x, j) for x in (calibration, test))
    mode, s = data.mode, cal.mode
    c, d = cal.d, data.d
    q = donor.mean(0)
    mean = d * q[mode]
    modal = d * template[mode]
    freq = conditional(c > 0, s, 2)
    num, den = (conditional(x ** 2, s, 2) for x in (cal.u, c))
    opt = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    p = ndtr(data.x) ** (len(o) - 1)
    pooled = data.f @ regression(cal.f, cal.u)
    fit, projected = maps(cal, data, s, mode, 2)
    o2 = maps(cal, data, cal.record, data.record, 2)[1]
    o3 = maps(cal, data, cal.rank, data.rank, 3)[1]

    # Leaky positive controls. Rank reveals the last class in the middle band.
    forced = (d * q[data.record]) @ o.T
    forced[:, -1] = np.where(data.rank == 1, np.inf, -np.inf)
    old = projected @ o.T
    old[:, -1] = np.where(data.win == len(o) - 1, np.inf, -np.inf)

    # Replace one projected activation by the true hinge. Uniform averages over all units.
    col_norm2 = np.sum((o - o.mean(0)) ** 2, 0)
    var = ((cal.u - fit) ** 2).mean(0) * col_norm2
    # Gates entirely on one side in each branch have zero projection error in exact arithmetic.
    mixed = np.any([np.any(c[s == k] > 0, 0) & np.any(c[s == k] < 0, 0) for k in (0, 1)], 0)
    order = np.lexsort((-np.mean(c ** 2, 0) * col_norm2, -np.where(mixed, var, 0)))
    top = order[0]
    energy = np.argmax((cal.u ** 2).mean(0) * col_norm2)
    residual = data.u - projected
    base = projected @ o.T

    def patch(i, sign=1):
        return base + sign * (residual[:, i, None] * o[:, i])

    y = []
    for u in (
        data.u, mean, modal, d * donor[np.arange(len(d)) % len(donor), mode], d * signs(a)[mode],
        d * q.mean(0), d * .5, d * (q[1] + p * (q[0] - q[1])), data.r * q[mode], d * q[1 - mode],
        d * freq[mode], d * (freq[mode] > .5), d * opt[mode], pooled, projected,
        d * q[data.record], o2, o3
    ):
        y.append(counts(data, u @ o.T))
    y.extend(counts(data, z) for z in (forced, old, patch(top), patch(top, -1)))
    y.append(np.mean([counts(data, patch(i)) for i in range(len(a))], 0))
    y.append(counts(data, patch(energy)))
    for k in (2, 4, 8):
        keep = order[:k]
        y.append(counts(data, base + residual[:, keep] @ o[:, keep].T))
    assert len(y) == len(DEC)

    # Physically remove one final recurrent drive. Forecast using no post-edit logits.
    contrast = (q[0] - q[1]) ** 2 * np.mean(cal.r ** 2, 0) * col_norm2
    i = np.argmax(contrast)
    new = (data.x * a[i]).clip(min=0)
    actual = data.u.copy()
    actual[:, i] = new[:, 0]
    target = (actual @ o.T).argmax(1)
    delta = -data.r[:, i:i + 1]
    shifts = [new - u[:, i:i + 1] for u in (projected, mean, modal, pooled)]
    shifts.extend([delta * (data.d[:, i:i + 1] > 0), delta / 2, new - data.u[:, i:i + 1]])
    edit = [edit_scores(data, data.z + v * o[:, i], target) for v in shifts]
    assert len(edit) == len(EDIT) and edit[-1][1] == edit[-1][2]
    ids = [j, top, energy, i, np.sum(data.mode != data.record), np.sum(data.mode == 0),
           np.sum(data.record == 0), np.sum((data.z == data.z.max(1)[:, None]).sum(1) > 1)]
    return np.array(y), np.array(edit), np.array(ids)


def experiment(warm, final, seed, n=4096):
    k = len(final[2])
    template = templates(final)
    donor = slopes(final, quartets(rng(seed, 0), n, k))[1]
    test = quartets(rng(seed, 1), n, k)
    ex = exchange(warm, final, test, donor, template)
    cal, obs = [rng(seed, i).standard_normal((2 * n, k)) for i in (2, 3)]
    return (ex, *decisions(final, cal, obs, donor, template))
