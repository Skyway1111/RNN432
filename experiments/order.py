"""Which part of the final comparison is missing at warmup?
Finding: research/findings/order.md
"""

import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import ndtr, ndtri

from az import evidence, field, model, native
from experiments import quartet as q
from experiments import veto

FILE = Path(__file__).resolve().parents[1] / "results/experiments/order.npz"
AGES = (4096, 16384, 65536, 1048576)
SIGNS = np.array([1.0, -1.0, -1.0, 1.0])
TAGS = [
    "positive",
    "order",
    "response",
    "R",
    "centered",
    "pair",
    "C",
    "win",
    "only_o",
    "only_v",
    "both",
    "tie",
]
ROOTS = (5233000, 5234000, 5235000)


def oracle(z, a, b):
    n = len(z)
    i = np.arange(n)
    za = z[i, :, a]
    zb = z[i, :, b]
    z = z.copy()
    z[i, :, a] = z[i, :, b] = -np.inf
    other = z.max(-1)
    f = za - zb
    m, o, v, d = (f @ np.vstack((q.BASIS, SIGNS)).T).T / 4
    sign = SIGNS
    true = np.where(sign > 0, za, zb)
    pair = (sign * f).min(1) > 0
    win = pair & ((true - other).min(1) > 0)
    # A constant shift of a vs b raises both positive examples equally and lowers the others.
    lo = -np.minimum(f[:, 0], f[:, 3])
    hi = -np.maximum(f[:, 1], f[:, 2])
    R = lo < hi
    lb = np.maximum(lo, 2 * (other[:, [0, 3]] - za[:, [0, 3]]).max(1))
    ub = np.minimum(hi, 2 * (zb[:, [1, 2]] - other[:, [1, 2]]).min(1))
    C = lb < ub
    order = (f[:, 0] > f[:, 2]) & (f[:, 3] > f[:, 1])
    response = (f[:, 0] > f[:, 1]) & (f[:, 3] > f[:, 2])
    assert np.array_equal(order & response, R) and np.all(~win | (pair & C)) and np.all(~C | R)
    tol = 2e-12 * np.maximum(1, np.max(abs(f), axis=1))
    equal = (np.abs(d - np.abs(o)) < tol) | (np.abs(d - np.abs(v)) < tol)
    assert np.all((order == (d > abs(o))) | equal)
    assert np.all((response == (d > abs(v))) | equal)
    optimum = (abs(o + v) - abs(o - v)) / 2
    np.testing.assert_allclose((hi + lo) / 2, optimum - m, atol=1e-11)
    np.testing.assert_allclose((hi - lo) / 2, d - np.maximum(abs(o), abs(v)), atol=1e-11)
    J = np.maximum(0, 2 * other - za - zb)
    u = J - (f - m[:, None]) * sign + d[:, None]
    np.testing.assert_allclose(u[:, [0, 3]].max(1) - d - m, lb, atol=1e-11)
    np.testing.assert_allclose(d - u[:, [1, 2]].max(1) - m, ub, atol=1e-11)
    mid = (lb + ub)[:, None] / 4
    a1, b1 = za + mid, zb - mid
    check = (np.where(sign > 0, a1, b1) > np.maximum(np.where(sign > 0, b1, a1), other)).all(1)
    assert np.all((C == check) | (abs(lb - ub) < tol))
    # Centering at zero succeeds iff D exceeds |o|+|v|.
    return np.column_stack(
        [
            d > tol,
            order,
            response,
            R,
            d > abs(o) + abs(v),
            pair,
            C,
            win,
            ~order & response,
            order & ~response,
            ~order & ~response,
            equal,
        ]
    )


def assay(w, seed, n):
    p, x, a, b, mass = q.prefixes(seed, n)
    m, s = p[np.arange(n), 0, a], p[np.arange(n), 0, b]
    frac = (m - s) / (x[:, 0] - x[:, 1])
    order = np.argsort(frac)
    start = np.cumsum(mass[order]) - mass[order]
    edges = np.linspace(0, 1, 5)
    quarter = 4 * np.maximum(
        0, np.minimum((start + mass[order])[:, None], edges[1:]) - np.maximum(start[:, None], edges[:-1])
    )
    weights = np.column_stack([mass, quarter[np.argsort(order)]])
    np.testing.assert_allclose(weights.sum(0), 1.0, atol=1e-11)
    stats = []
    for theta in w:
        u, r, o = field.unpack(theta, 16, 10)
        g = q.drives(u, r, p)
        z = (np.maximum(0, g[:, :, None, :] + x[:, None, :, None] * u) @ o.T).reshape(n, 4, 10)

        small = min(128, n)
        inputs = np.concatenate(
            [p[:small].repeat(2, axis=1), np.tile(x[:small], (1, 2))[:, :, None]], axis=-1
        )
        ref = model.logits([model.W(u, r, o)], torch.from_numpy(inputs.reshape(1, -1, 10)))[0].numpy()
        np.testing.assert_allclose(ref, z[:small].reshape(-1, 10), rtol=1e-11, atol=1e-10)
        stats.append(oracle(z, a, b))
    stats = np.stack(stats)
    warm, final = stats[1], stats[-1]
    select = ~warm[:, 7] & final[:, 7]
    gain = mass @ (warm & select[:, None])
    byage = weights.T @ stats
    # Every paired transition, classified by mutually exclusive failures.
    phase = np.stack(
        [
            stats[:, :, 8],
            stats[:, :, 9],
            stats[:, :, 10],
            stats[:, :, 3] & ~stats[:, :, 5],
            stats[:, :, 5] & ~stats[:, :, 7],
            stats[:, :, 7],
        ],
        axis=2,
    )
    assert (phase.sum(2) == 1).all()
    moves = (phase[:-1].transpose(0, 2, 1) * mass) @ phase[1:]
    return byage, np.r_[mass @ select, gain], moves


def edges(net, data, verify):
    p, x, a, b, _mass = data
    n = len(p)
    i = np.arange(n)
    M, S = p[i, 0, a], p[i, 0, b]
    t = np.column_stack([x, M, S])
    u, r, o = map(np.ascontiguousarray, field.unpack(net, 16, 10))
    drive = q.drives(u, r, p)
    z = np.maximum(0, drive[:, :, None] + x[:, None, :, None] * u) @ o.T
    labels = np.stack((a, b, b, a), 1)
    wins = (z.reshape(-1, 4, 10).argmax(-1) == labels).all(1)
    raw = z[i, :, :, a] - z[i, :, :, b]
    g = raw[:, 0] - raw[:, 1]
    v = np.empty((n, 22))
    w = np.ascontiguousarray(o[a] - o[b])
    native.kernel(__file__, "measure", (native.INT, *(native.F64,) * 5), "-march=native")(
        n, u, drive, w, t, v
    )
    np.testing.assert_allclose(g, v[:, :2], rtol=1e-10, atol=1e-10)
    assert abs(v[:, [13, 20, 21]]).max() < 1e-9
    assert np.all((v[:, [10, 11, 17, 18]] >= -1e-10) & (v[:, [10, 11, 17, 18]] <= 1 + 1e-10))
    independent(net, p[:verify], t[:verify], drive[:verify], a[:verify], b[:verify], v[:verify])
    return wins, v


def independent(net, p, t, drive, a, b, v):

    u, r, o = field.unpack(net, 16, 10)
    assert (u != 0).all()
    n = len(a)
    allx = np.sort(np.column_stack([t, (-drive / u).reshape(n, -1)]), 1)
    probe = np.column_stack([allx, (allx[:, 1:] + allx[:, :-1]) / 2])
    k = probe.shape[1]
    xx = np.empty((n, 2, k, 10))
    xx[:, :, :, :9] = p[:, :, None]
    xx[:, :, :, 9] = probe[:, None]
    pred = (
        model.logits([model.W(u, r, o)], torch.from_numpy(xx.reshape(1, -1, 10)))
        .numpy()
        .reshape(n, 2, k, 10)
    )
    i = np.arange(n)
    f = pred[i, :, :, a] - pred[i, :, :, b]
    signed = f[:, 0] - f[:, 1]
    # At remote knots the inputs can be enormous and almost all of two logits can cancel.
    extended = np.longdouble
    h = np.maximum(0, drive.astype(extended)[:, :, None] + probe.astype(extended)[:, None, :, None] * u)
    g = np.sum((h[:, 0] - h[:, 1]) * (o[a] - o[b])[:, None], axis=2)
    bound = np.sum((h[:, 0] + h[:, 1]) * (np.abs(o[a]) + np.abs(o[b]))[:, None], axis=2)
    assert (abs(signed - g) < 1e-10 + 1e-13 * bound).all()
    residual = abs((g[:, :35] + g[:, 1:36]) / 2 - g[:, 36:])
    assert (residual < 1e-10 + 1e-15 * (bound[:, :35] + bound[:, 1:36])).all()
    g = g.astype(float)
    for row in range(n):
        x = allx[row]
        y = g[row, :36]
        for end, m in [(0, 7), (1, 14)]:
            sign = 1 if end == 0 else -1
            q = y * sign
            edge = t[row, end + 2]
            later = t[row, end]
            np.testing.assert_allclose(q[(x - edge) * sign >= 0].max(), v[row, m], atol=2e-8)
            np.testing.assert_allclose(q[(x - later) * sign >= 0].max(), v[row, m + 1], atol=2e-8)
            for j, threshold in enumerate((edge, later)):
                total = 0.0
                for l, h, s1, s2 in zip(x[:-1], x[1:], q[:-1], q[1:]):
                    if h == l or max(s1, s2) <= 0:
                        continue
                    if s1 * s2 <= 0:
                        root = (l * s2 - h * s1) / (s2 - s1)
                        if s1 <= 0:
                            l = root
                        else:
                            h = root
                    if end == 0:
                        l = max(l, threshold)
                    else:
                        h = min(h, threshold)
                    if h > l:
                        total += ndtr(h) - ndtr(l)
                if v[row, 4 + end] * sign > 0:
                    total += ndtr(-x[-1]) if end == 0 else ndtr(x[0])
                expected = total / ndtr(-sign * threshold)
                np.testing.assert_allclose(v[row, m + 3 + j], expected, atol=1e-7)


def record_metrics(win, v, cond):
    high, low = v[:, 0] > 0, v[:, 1] < 0
    upper, lower = v[:, 4] > 0, v[:, 5] < 0
    # Preserve exact raw signs, plus a sensitivity check for borderline cases.
    tiny = np.max(np.abs(v[:, [0, 1, 4, 5, 8]]) <= 1e-11 * np.maximum(1, v[:, 6, None]), 1)

    highbad = cond * (~high)
    lowbad = cond * (~low)
    positive = v[:, 8] > 0
    return np.r_[
        cond.sum(),
        cond @ high,
        cond @ low,
        cond @ upper,
        cond @ lower,
        highbad @ positive,
        highbad @ v[:, 10],
        highbad @ (positive & upper),
        highbad @ v[:, 11],
        lowbad @ (v[:, 15] > 0),
        lowbad @ v[:, 17],
        lowbad @ (v[:, 5] < 0),
        cond @ tiny,
        cond @ (v[:, 2] > 0),
        cond @ (v[:, 3] < 0),
        cond @ (v[:, 12] > 1),
        cond @ (high & ~upper),
        cond @ (~high & upper),
        cond @ (low & ~lower),
        cond @ (~low & lower),
        cond @ v[:, 10],
        cond @ v[:, 17],
        cond @ (high & low),
        cond @ win,
    ]


def measure(models, i, seed, n):
    data = q.prefixes(seed + i, n)
    p = data[-1]
    states = [edges(w, data, 4) for w in models]
    allgain = ~states[0][0] & states[-1][0]
    rates = []
    for win, v in states:
        rates.append([record_metrics(win, v, p), record_metrics(win, v, p * allgain)])
    return rates


def pieces(theta, inputs, extra, scale=None):
    prefix, x, a, b, _mass = inputs
    u, r, o = field.unpack(theta, 16, 10)
    if scale is not None:
        u = u * scale
        r = r * scale[:, None] / scale[None, :]
        o = o / scale
    z = q.drives(u, r, prefix)
    d = z[:, 0] - z[:, 1]
    c = (o[a] - o[b]) * d
    s = abs(d)[:, None]
    y = np.column_stack((x, extra))[:, :, None] * u[None, None]
    right = z.max(1)[:, None] + y
    active = np.divide(right, s, out=(right > 0).astype(float), where=s > 0).clip(0.0, 1.0)
    mid = (z.mean(1)[:, None] + y[:, :2]) > 0
    lim = np.array([u > 0, u < 0])
    direct = np.maximum(z[:, 0, None] + y, 0) - np.maximum(z[:, 1, None] + y, 0)
    np.testing.assert_allclose(d[:, None] * active, direct, atol=1.0e-10)
    return c, active, mid, lim


def verify(theta, inputs, c, g, scale):

    p, x, a, b, _mass = inputs
    n = len(p)
    k = min(n, 96)
    stack = np.concatenate([p[:k].repeat(2, 1), np.tile(x[:k], (1, 2))[:, :, None]], -1)
    z = (
        model.logits(
            [model.W(*field.unpack(theta, 16, 10))], torch.from_numpy(stack.reshape(1, -1, 10))
        )[0]
        .numpy()
        .reshape(k, 4, 10)
    )
    j = np.arange(k)
    f = z[j, :, a[:k]] - z[j, :, b[:k]]
    np.testing.assert_allclose(
        (c[:k, None] * g[:k, :2]).sum(-1), f[:, :2] - f[:, 2:], atol=1.0e-9, rtol=1.0e-10
    )
    # Dyadic and non-dyadic unit changes must be different parameterizations of the same signed effects.
    for s in (scale, 2.0 ** np.rint(np.log2(scale))):
        c2, g2, _, _ = pieces(theta, tuple(u[:k] for u in inputs), x[:k], s)
        np.testing.assert_allclose(c2, c[:k], rtol=1.0e-9, atol=1.0e-9)
        np.testing.assert_allclose(g2[:, :2], g[:k, :2], rtol=1.0e-7, atol=1.0e-7)


def sample(ws, j, root, n):
    inputs = q.prefixes(root + j, n)
    p, _x, a, b, mass = inputs
    rng = np.random.default_rng([root + j, 5235901])
    m, s = p[np.arange(n), 0, a], p[np.arange(n), 0, b]
    extra = np.c_[-ndtri(rng.random(n) * ndtr(-m)), ndtri(rng.random(n) * ndtr(s))]
    order = rng.choice(n, n, p=mass)
    scale = np.exp(rng.uniform(-3, 3, 16))
    comps = [pieces(w, inputs, extra) for w in ws]

    def outcome(c, g):
        y = (c[:, None] * g).sum(-1) * np.array([1, -1])
        return np.c_[y > 0, (y > 0).all(-1)]

    scores = []
    changes = []
    for theta, (c, g, mid, lim) in zip(ws, comps):
        verify(theta, inputs, c, g, scale)
        actual = outcome(c, g[:, :2])
        table = np.stack(
            [outcome(c, h[:, :2]) for _, h, *_ in comps]
            + [outcome(c, g[:, 2:]), outcome(c, mid), outcome(c, g[order, :2]), outcome(c, lim)],
            axis=1,
        )
        scores.append(np.einsum("i,ijk->jk", mass, table))
        changes.append(np.einsum("i,ijk->jk", mass, table != actual[:, None]))
    return scores, changes


def draw(seed, n, length=10):
    """Condition on max in last slot by symmetry, thin by min(1, Phi(S)/Phi(-M))."""
    g = np.random.default_rng(seed)
    chunks, need = [], n
    while need:
        x = g.normal(size=(need + 32, length))
        i = np.arange(len(x))
        j = x.argmax(1)
        x[i, j], x[:, -1] = x[:, -1].copy(), x[i, j]
        s, m = np.partition(x[:, :-1], -2, axis=1)[:, -2:].T
        take = np.flatnonzero(g.random(len(x)) * ndtr(-m) < ndtr(s))
        chunks.append(x[take[:need]])
        need = max(0, need - len(take))
    x = np.concatenate(chunks)
    i = np.arange(n)
    b, a = x[:, :-1].argsort(1)[:, -2:].T
    s, m = x[i, b], x[i, a]
    y = x[:, :-1].copy()
    y[i, a], y[i, b] = s, m
    h, l = x[:, -1], ndtri(g.random(n) * ndtr(s))
    assert (h > m).all() and (s > l).all()
    return np.stack([x[:, :-1], y], 1), np.c_[h, l], a, b


def repairs(models, key, root):
    with evidence.arrays("gate-polytope", key) as z:
        early = z["native"]
        final = z["final"]
        states = z["flags"] > 0
    with evidence.arrays("gate-polytope", "lock_" + key) as z:
        locked = z["lock"][:, :, 0] > 0
    outputs = []
    for j, w in enumerate(models):
        p, x, a, b = draw(root + j, 64)
        xx = np.concatenate([p.repeat(2, axis=1), np.tile(x, (1, 2))[:, :, None]], axis=2).reshape(
            -1, 10
        )

        first, last = (oracle(veto.logits(t, xx).reshape(-1, 4, 10), a, b) for t in w[[1, -1]])
        np.testing.assert_array_equal(first[:, 7], early[j])
        np.testing.assert_array_equal(last[:, 7], final[j])
        outputs.append(first)
    s = np.stack(outputs)
    n = np.stack([s[..., 3], s[..., 2], s[..., 1], s[..., 0]], axis=2)
    assert not (states[:, :, 0] & ~n[:, :, 0]).any()
    print(key, "among warm failures followed by final wins")
    print("gate change, N, permitting free output offsets shared / by order / by last / both additive")
    for name, mask in [
        ("any", True),
        ("all active", states[:, :, 0]),
        ("D per gate", states[:, :, 1]),
        ("total D", locked),
        ("full", states[:, :, 3]),
    ]:
        take = (~early & final) & mask
        print(name, take.sum(), n[take].sum(0))


def contrasts(r, flows):
    w = r[:, 1, 0]
    f = r[:, -1, 0]
    a = r[:, 1, 1:]
    d = a[:, :, 9] - a[:, :, 8]
    return np.column_stack(
        [
            w[:, 3],
            f[:, 3] - w[:, 3] - 0.45 * (f[:, 7] - w[:, 7]),
            flows[:, 4],
            w[:, 3] - w[:, 4],
            w[:, 3] - w[:, 6],
            w[:, 6] - w[:, 7],
            w[:, 9] - w[:, 8],
            d[:, 0] - d[:, 3],
        ]
    )


def stats(y):
    z, a = y[..., 0, 1, :], y[..., -1, 0, :]
    n = z[..., 0]
    high = n - z[..., 1]
    low = n - z[..., 2]
    return np.stack(
        [
            high / n,
            low / n,
            (high - low) / n,
            z[..., 5] / high,
            z[..., 6] / high,
            z[..., 7] / z[..., 5],
            a[..., 1],
            a[..., 1] - a[..., 3],
        ],
        axis=-1,
    )


def claims(y):
    x = y[..., 0, :, :, 0]
    r = y[..., 1, :, :, 0]
    w = x[..., 0, 0]
    f = x[..., 2, 2]
    share = 0.5 * (f - x[..., 0, 2] + x[..., 2, 0] - w) / (f - w)
    return np.stack(
        [
            share,
            f - x[..., 2, 0],
            x[..., 0, 2] - w,
            f - x[..., 2, 5],
            f - x[..., 2, 3],
            f - x[..., 2, 4],
            r[..., 2, 4],
            f - x[..., 2, 6],
        ],
        axis=-1,
    )


def generate(ws, j, offset):
    w = ws[j]
    a, b, c = assay(w, ROOTS[0] + offset + j, 8192)
    p = measure(w[1:], j, ROOTS[1] + offset, 4096)
    x = sample(w[1:], j, ROOTS[2] + offset, 4096)
    return (a, b, c, p, x)


KEYS = ("rates", "flow", "moves", "record", "exchange")


def test(archive, models, full):
    for k in (0, 1):
        for j in range(len(models)) if full else (0, 175, 176, 303):
            values = generate(models, j, 400 * k)
            for key, v in zip(KEYS, values):
                np.testing.assert_allclose(v, archive[key][k, j], atol=2e-12, rtol=2e-12)


def joint(point, draw):
    y = np.concatenate(point)
    samples = np.column_stack(draw)
    se = samples.std(0, ddof=1)
    width = np.quantile((np.abs(samples - y) / se).max(1), 0.95) * se
    print(np.column_stack([y, y - width, y + width]).round(6))


def report(archive, trial):
    rates, flow, moves, record, exchange = [archive[k][trial] for k in KEYS]
    print("panel", trial, "ages", AGES)
    print("rates", TAGS)
    for task, seed in enumerate((5233900, 5234900, 5235900)):
        rng = np.random.default_rng(seed)
        point = []
        draw = []
        for group in veto.GROUPS:
            x = rates[group]
            n = len(x)
            w = rng.multinomial(n, np.full(n, 1 / n), size=20000) / n
            if task == 0:
                y = flow[group]
                t = contrasts(x, y)
                sample = w @ t
                sample[:, 2] /= w @ y[:, 0]
                avg = t.mean(0)
                avg[2] /= y[:, 0].mean()
                print(n, "rates by age", x[:, :, 0].mean(0).round(5))
                print("Among later gains", (y.mean(0)[1:] / y[:, 0].mean()).round(5))
                print("Warm quartiles only o, only v", x[:, 1, 1:, 8:10].mean(0).round(5))
                print("Transition: only o, only v, both, pair offset, outsider, pass")
                print(moves[group].mean(0).round(5))
            else:
                t = (record if task == 1 else exchange)[group]
                fn = stats if task == 1 else claims
                raw = t.mean(0)
                avg = fn(raw)
                sample = fn((w @ t.reshape(n, -1)).reshape(-1, *t.shape[1:]))
                if task == 1:
                    print(n, "record, low, infinite record and infinite low")
                    print(raw[:, 0, 1:5].round(5))
                    print("All weighted record metrics, all vs later gains", raw.round(6))
                else:
                    print(
                        n,
                        "accuracy then disagreement, c by age, q by age / redraw / middle / unrelated / limit",
                    )
                    print("H, L, both", raw.transpose(0, 3, 1, 2).round(5))
                    z = raw[0, ..., 0]
                    print("Interaction remainder", z[2, 2] - z[2, 0] - z[0, 2] + z[0, 0])
            point.append(avg)
            draw.append(sample)
        print(
            (
                "2470 R, gain minus .45 Y gain, R among later wins, R minus centered, R-C, C-Y, v-o, quartile difference",
                "2484 H fails, L fails, difference, higher possible, redraw, positive limit among possible, F high, F high minus limit",
                "2499 share c, loss with W gates, gain with F gates, losses with unrelated / redraw / midpoint, midpoint disagreements, sign loss",
            )[task]
        )
        print("176 then 128 learners, point and simultaneous 95% bounds")
        joint(point, draw)


def main():
    models = veto.models()
    with np.load(FILE) as z:
        archive = {key: z[key] for key in KEYS}
    if {"--verify", "--verify-all"} & set(sys.argv):
        test(archive, models, "--verify-all" in sys.argv)
    for j in (0, 1):
        report(archive, j)
    for key, root in [("restrict", 5440000), ("rrepeat", 5444000)]:
        repairs(models, key, root)


if __name__ == "__main__":
    main()
