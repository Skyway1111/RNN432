"""How record vetoes change the scale of the final comparison.
Finding: research/findings/veto.md
"""

import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from az import evidence, field, panel
from experiments import quartet as q

FILE = Path(__file__).resolve().parents[1] / "results/experiments/veto.npz"
GROUPS = (slice(0, 176), slice(176, None))


def state(theta, x):
    a, r, o = field.unpack(theta, 16, 10)
    h = np.zeros((len(x), 16))
    for v in x.T[:-1]:
        h = np.maximum(0, h @ r.T + v[:, None] * a)
    return a, h @ r.T, o


def logits(theta, x):
    a, u, o = state(theta, x)
    return np.maximum(0, u + x[:, 9, None] * a) @ o.T


def veto(theta):
    a, _, o = field.unpack(theta, 16, 10)
    c = o[:9].mean(0) - o[9]
    k = a.clip(0) * c
    i = k.clip(0).argmax()
    return c, k, i, max(0, k[i])


def cal(theta, x, test):
    z = logits(theta, x)
    if test:
        np.testing.assert_array_equal(z.argmax(-1), panel.choices(theta, x)[0])
    high = np.sort(z, axis=1)[:, ::-1]
    gaps = high[:, 0:1] - high[:, 1:]
    return np.r_[np.sqrt(np.mean(gaps**2, 0)), np.sqrt(np.mean(np.var(z, axis=1)))]


def calibration(w, i, n):
    data = q.prefixes(5214100 + i, n)
    x = np.random.default_rng(5214400 + i).standard_normal((n, 10))
    new = []
    states = []
    signs = []
    for age in q.PRIMARY:
        theta = w[i, age]
        s, sc, u, k, y, cf, zeros = q.decompose(theta, data, True)
        c = cal(theta, x, True)
        assert np.all(c > 0)
        new.append(np.column_stack([sc[:, :3], np.broadcast_to(c, (n, len(c)))]))
        signs.append(data[-1] @ y[:, [0, 1, 2]])
        states.append(s)
    scores = q.swap_scores(np.stack(states), data[-1], np.stack(new))
    arr = np.array(states)
    scales = np.array(new)
    p = data[-1]
    for j in range(2):
        # Independent signed tally for cases that depend on exchange order.
        x1 = arr[j, :, 0, None] * scales[2]
        x2 = arr[2, :, 0, None] * scales[j]
        y1 = arr[j, :, 1:].max(1)[:, None] * scales[2]
        y2 = arr[2, :, 1:].max(1)[:, None] * scales[j]
        cross = (x2 > y1).astype(int) - (x1 > y2)
        np.testing.assert_allclose(p @ cross, 2 * scores[j, 1] - scores[j, 0], atol=2e-12)
    return scores, np.array(signs), scales[:, :, 3:].mean(1)


def project(a):
    g = a[..., 0, :]
    share = a[..., 1, :] / g
    return np.stack(
        [share[..., 0, 3], share[..., 0, 2], *(share[..., j, 3] - share[..., j, 2] for j in range(2))],
        -1,
    )


def calibration_report(s, t, c):
    print("Rows warmup, 65,536, terminal. Columns D>0, pair success, joint success")
    print(t.mean(0))
    print("age × kth gap (last col logit rms)")
    print(c.mean(0).round(4))
    print("C,Q,U,gap2..10,iid std")
    print((s.mean(0)[:, 1] / s.mean(0)[:, 0]).round(4))
    w = np.random.default_rng(5214901).multinomial(len(s), np.full(len(s), 1 / len(s)), size=20000)
    a = project(s.mean(0))
    b = project((w @ s.reshape(len(s), -1)).reshape(-1, *s.shape[1:]) / len(s))
    sd = b.std(0, ddof=1)
    q = np.quantile(np.max(abs((b - a) / sd), axis=1), 0.95)
    print("four joint bands", np.c_[a, a - q * sd, a + q * sd])
    print(
        "opposite sides",
        np.sum(
            (2 * s[:, :, 1, 3] > s[:, :, 0, 3])
            & (2 * s[:, :, 1, 2] < s[:, :, 0, 2])
            & (s[:, :, 0, 2] > 0),
            axis=0,
        ),
    )


ages = np.array([4096, 16384, 65536, 1048576])


def models():
    a = q.weights()[16:][:, [0, *q.PRIMARY]]
    with (
        evidence.arrays("paired-ranks", "prefix") as z,
        evidence.arrays("paired-ranks", "late_end") as v,
    ):
        i = np.searchsorted(z["ages"], ages[:-1])
        assert np.array_equal(z["ages"][i], ages[:-1])
        pre = z["state"][:, i, 0]
        post = v["w"][:128, list(v["arms"]).index("N")]
        np.testing.assert_array_equal(pre[:, -1], post[:, 0])
        b = np.concatenate([pre, post[:, -1:]], 1)
    assert b.shape == (128, 4, 432)
    return np.concatenate([a, b]).astype(float)


def scales(theta, x):
    out = logits(theta, x)
    pred, _ = panel.choices(theta, x)
    assert np.array_equal(out.argmax(1), pred)
    n = len(x)
    row = np.arange(n)
    low = out.argmin(1)
    z = out - out.mean(1, keepdims=True)
    v = (z * z).mean(1)
    scale = v.mean()
    removed = z * z / 9
    pos = x.argsort(1)[:, ::-1]
    rank = pos.argsort(1)
    rr = np.take_along_axis(removed, pos, axis=1)
    sr = np.sort(out, axis=1)
    lowm = removed[row, low]
    np.testing.assert_allclose(v - lowm, np.var(sr[:, 1:], axis=1) * 0.9, atol=1e-10)
    extra = [np.mean((sr[:, -1] - sr[:, -2]) ** 2), np.mean((sr[:, -1] - sr[:, 0]) ** 2)]
    ex = np.column_stack([lowm, rr, removed]).mean(0)
    # scale 0 full 1 no min 2..11 no input rank 1..10 12..21 no position 1..10 22 gap 23 width
    norm = np.sqrt(np.r_[scale, scale - ex, extra])
    assert (norm > 0).all()
    freq = np.stack([np.bincount(low, minlength=10), np.bincount(rank[row, low], minlength=10)]) / n
    energy = (
        np.stack([np.bincount(low, lowm, minlength=10), np.bincount(rank[row, low], lowm, minlength=10)])
        / n
    )
    total = np.column_stack([v, lowm, rr[:, 0], rr[:, -1], removed[:, -1]]).mean(0)
    return norm, total, freq, energy


def trial(w, i, n):
    key = i + 16 if i < 176 else 1000 + (i - 176)
    sample = q.prefixes(5215000 + key, n)
    x = np.random.default_rng(5215300 + key).standard_normal((n, 10))
    s, t, f, e = map(np.array, zip(*[scales(theta, x) for theta in w]))
    terms = np.stack([q.decompose(theta, sample, True)[0] for theta in w[1:]])
    z = q.swap_scores(terms, sample[-1], s[1:, None, :])
    return z, s, t, f, e


def claims(t):
    v = t[0]
    b = t[1:5] / v
    part = t[6:] / t[5]
    return np.array(
        [
            b[0],
            b[1] - b[2],
            b[1] - b[3],
            part[1],
            part[1] - part[0],
            part[2] - part[0],
            part[2] - part[21],
        ]
    )


def scale_report(arr):
    score, _, tot, freq, energy = arr
    rng = np.random.default_rng(5215999)
    test = []
    for sl in GROUPS:
        z = score[sl]
        v = tot[sl].mean(0)
        s = z.mean(0)
        point = s[:, 1] / s[:, 0]
        print("n", len(z), "ages", ages)
        print("energy min, max input, min input, last position\n", np.round(v[:, 1:] / v[:, :1], 4))
        print("mean ratios", np.round((tot[sl, :, 1:] / tot[sl, :, :1]).mean(0), 4))
        print("frequency of argmin by index/rank", freq[sl, -1].mean(0).round(4))
        print("energy of argmin by index/rank", (energy[sl, -1].mean(0) / v[-1, 0]).round(4))
        print("shares cols full, omit lowest, omit rank1..10 high→low, omit index0..9, top2 gap, range")
        print(point.round(4))
        xx = np.column_stack([tot[sl, -1], z[:, 0, 0, 0], z[:, 0, 1, :]])
        p = claims(xx.mean(0))
        boot = (rng.multinomial(len(z), np.full(len(z), 1 / len(z)), size=20000) @ xx) / len(z)
        test.append((p, claims(boot.T).T))
    p = np.hstack([a for a, b in test])
    b = np.hstack([b for a, b in test])
    sd = b.std(0, ddof=1)
    q0 = np.quantile(np.max(np.abs((b - p) / sd), axis=1), 0.95)
    print("critical", q0, "point low high\n", np.c_[p, p - q0 * sd, p + q0 * sd].round(5))


def edit(theta, x, check):
    a, r, o = field.unpack(theta, 16, 10)
    _, u, _ = state(theta, x)
    h = np.maximum(u + x[:, 9, None] * a, 0)
    z = h @ o.T
    centered = z - z.mean(axis=1, keepdims=True)
    l = z[:, :9].mean(1) - z[:, 9]
    c, k, i, s = veto(theta)
    slopes = k.clip(0)
    m = x[:, :9].max(1)
    d = np.maximum(x[:, 9] - m, 0)
    high = d > 0
    low = z.argmin(1) == 9
    hit = low & high
    truth = np.partition(x, -2, axis=1)[:, -2]
    t = (x == truth[:, None]).argmax(1)
    v = (centered**2).mean(1)
    weight = 0.09 * l * l
    assert np.allclose(v - weight, 0.9 * np.var(z[:, :9], axis=1))
    lift = c[i] * h[:, i] if s > 0 else np.zeros_like(l)
    # No edit, full, half, stronger suppression, all positive inputs, zero threshold.
    native = np.zeros_like(l)
    original = z.argmax(1)
    shifts = [native, lift, 0.5 * lift, -lift, h @ (c * (a > 0)), lift - s * x[:, -1].clip(min=0)]

    def scores(delta, index):
        zz = z.copy()
        zz[:, 9] += delta
        p = zz.argmax(1)
        ok = p == t
        if check and index in (0, 1, 2):
            target = o.copy()
            if s > 0:
                target[9, i] += c[i] * [0, 1, 0.5][index]
            pred, y = panel.choices(field.pack((a, r, target)), x)
            np.testing.assert_array_equal(y, t)
            np.testing.assert_array_equal(pred, p)
            np.testing.assert_array_equal((zz * 2).argmax(1), p)
        return np.array(
            [
                zz.var(1).mean(),
                ok.mean(),
                (ok & high).mean(),
                (p == 9).mean(),
                (high & (p == 9)).mean(),
                (p != original).mean(),
            ]
        )

    actual = np.stack([scores(delta, j) for j, delta in enumerate(shifts)])
    estimates = [
        native,
        s * d,
        np.maximum(a, 0) @ c * d,
        slopes.sum() * d,
        s * x[:, -1].clip(min=0),
        s * np.maximum(x[:, 9] - np.maximum(m, 0), 0),
        lift,
        np.full_like(l, s * np.sqrt(1 / np.pi)),
    ]
    mse = np.array([((l - y) ** 2 * high).mean() for y in estimates])
    raw = np.array(
        [
            v.mean(),
            (weight * hit).mean(),
            hit.mean(),
            high.mean(),
            s,
            i,
            weight.mean(),
            (weight * high).mean(),
            d @ d / len(x),
            (l * high).mean(),
            (lift * high).mean(),
            (lift * lift * high).mean(),
            (high & (lift > 0)).mean(),
            (lift > 0).mean(),
            (v * hit).mean(),
            (v * high).mean(),
        ]
    )
    return raw, mse, actual


def metrics(z):
    a = z[..., 0]
    return np.stack(
        [
            z[..., 1] / a,
            z[..., 2],
            z[..., 4] / z[..., 3],
            1 - z[..., 5] / a,
            z[..., 6] - z[..., 7],
            z[..., 8] / z[..., 9],
        ],
        axis=-1,
    )


def rho(x):
    y = rankdata(x, axis=-2)
    y -= y.mean(-2, keepdims=True)
    return np.prod(y, axis=-1).sum(-1) / np.sqrt(np.prod((y * y).sum(-2), axis=-1))


def edit_report(r, mse, scores):
    g = np.random.default_rng(5217001)
    print("MSE denominated in zero forecast. Predictors zero, one slope, signed sum, positive sum,")
    print("zero threshold, clipped maximum, observed gate, constant.")
    print("Edits native, full, half, reversed, all positive, zero threshold.")
    targets = [0.5, 0.06, 0.5, 0.3, 0.01, 0.8, 0.7]
    p = []
    reps = []
    for sl in GROUPS:
        a = r[sl]
        b = mse[sl]
        c = scores[sl]
        for j in range(4):
            d = a[:, j]
            m = b[:, j]
            q = c[:, j]
            print("age", ages[j], "slope 10/50/90", np.quantile(d[:, 4], [0.1, 0.5, 0.9]).round(3))
            print(
                "energy record,last argmin",
                d[:, 1].sum() / d[:, 0].sum(),
                "freq",
                d[:, 2].mean(),
                "error ratio",
                (m.sum(0) / m[:, 0].sum()).round(4),
            )
            print("var,accuracy,high hit/full,choose last,choose last on max,change")
            print(q.mean(0).round(5))
            print("energy fraction 10/50/90", np.quantile(d[:, 1] / d[:, 0], [0.1, 0.5, 0.9]).round(4))
            print(
                "top 1/5/10 starts fraction V",
                np.sort(d[:, 0])[::-1].cumsum()[[0, 4, 9]] / d[:, 0].sum(),
            )
        z = np.c_[d[:, 0:3], m[:, :2], q[:, 1, 0], q[:, 0, 1], q[:, 1, 1], q[:, 2, 2], q[:, 0, 2]]
        match = np.c_[d[:, 4], np.sqrt(m[:, 0] / d[:, 3])]
        po = np.r_[metrics(z.mean(0)), rho(match)]
        print("point", po)
        p.append(po)
        draws = []
        for j in range(40):
            k = g.integers(len(z), size=(500, len(z)))
            draws.append(np.column_stack([metrics(z[k].mean(1)), rho(match[k])]))
        reps.append(np.vstack(draws))
    p = np.concatenate(p)
    v = np.hstack(reps)
    se = v.std(0, ddof=1)
    q = np.quantile(np.max(abs((v - p) / se), 1), 0.95)
    print(
        "record-min share, frequency, relative hinge MSE, variance removed, accuracy lost, half retention, rho"
    )
    print("max z", q, "target, estimate, low, high")
    print(np.c_[targets * 2, p, p - q * se, p + q * se].round(5))


def measure(theta, xc, x, check=False):
    a, b, o = state(theta, xc)
    m = xc[:, :9].max(1).clip(0)
    err = np.sqrt(np.mean((b + m[:, None] * a) ** 2, axis=0))
    e = np.divide(err, abs(a), out=np.full_like(a, np.inf), where=a != 0).argmin()
    c, k, i, s = veto(theta)
    _, u, _ = state(theta, x)
    h = np.maximum(0, u + x[:, 9, None] * a)
    z = h @ o.T
    high = x[:, 9] > x[:, :9].max(1)
    truth = x.argsort(1)[:, -2]
    old = z.argmax(1)
    ok = old == truth
    v = z.var(1).mean()
    l = z[:, :9].mean(1) - z[:, 9]
    energy = (0.09 * l * l * high * (z.argmin(1) == 9)).mean() / v
    lift = c[i] * h[:, i] if s > 0 else np.zeros(len(x))
    gap = z[:, :9].max(1) - z[:, 9]
    after = np.where(lift > gap, 9, old)
    half = np.where(0.5 * lift > gap, 9, old)
    lost = ok & (after != old)
    gained = (~ok) & (after == truth)
    if check:
        for pred, portion in zip([old, after, half], [0, 1, 0.5]):
            w = o.copy()
            if s > 0:
                w[9, i] += portion * c[i]
            obs, y = panel.choices(field.pack((a, field.unpack(theta, 16, 10)[1], w)), x)
            np.testing.assert_array_equal(y, truth)
            np.testing.assert_array_equal(obs, pred)
    return np.array(
        [
            s,
            k.sum(),
            a[e] > 0,
            i == e,
            energy,
            (ok & high).mean(),
            ((half == truth) & high).mean(),
            (lost & high).mean(),
            (lost & ~high).mean(),
            gained.mean(),
            (after != old).mean(),
            (lost * (lift - gap)).mean() / np.sqrt(v),
            ok.mean(),
            (lift > 0).mean(),
            e,
            i,
            a[i],
            c[i],
        ]
    )


def acquire(indices, n=4096):
    with evidence.arrays("paired-ranks", "late_end") as z:
        np.testing.assert_array_equal(z["arms"], ["N", "D", "C", "D/C"])
        w = z["w"][:, :, -1].astype(float)
    out = []
    for j in indices:
        a, b = [
            np.random.default_rng([5218000, j, q]).normal(size=(size, 10))
            for q, size in enumerate([n // 2, n])
        ]
        out.append([measure(theta, a, b, j % 16 == 0) for theta in w[j]])
    return np.array(out)


def summary(data, weights):
    """Compute crossfit errors from weighted training and test moments by parity."""
    s, k, e, same, frac, p, q = data.transpose(2, 0, 1)[:7]
    mask = (s >= 100).astype(float)

    def total(x):
        return weights @ x.sum(1)

    def ratio(x, y):
        return total(x) / total(y)

    hi = ratio(q * mask, p * mask)
    lo = ratio(q * (1 - mask), p * (1 - mask))
    delta = ratio(frac * mask, mask) - ratio(frac * (1 - mask), 1 - mask)

    def err(x):
        features = np.stack([np.ones_like(x), x, x * x, frac, frac * frac, x * frac], 2).sum(1)
        even, odd = [(weights[:, a::2] @ features[a::2]).T for a in (0, 1)]
        res = 0
        for tr, te in [(even, odd), (odd, even)]:
            n, b, c, d, f, g = tr
            den = c - b * b / n
            slope = np.divide(g - b * d / n, den, out=np.zeros_like(den), where=den > 1e-10)
            const = (d - slope * b) / n
            n, b, c, d, f, g = te
            res += f + n * const**2 + c * slope**2 + 2 * (b * slope * const - d * const - g * slope)
        return res / total(np.ones_like(x))

    a = err(np.log1p(s))
    b = err(e)
    c = err(np.log1p(k.clip(0)))
    return np.stack(
        [
            ratio(e == mask, np.ones_like(s)),
            ratio(same * mask, mask),
            hi,
            hi - lo,
            delta,
            a / b,
            a / c,
            a,
            b,
            c,
        ],
        1,
    )


def polarity_report(rows):
    g = np.random.default_rng(5218001)
    allw = g.multinomial(192, np.full(192, 1 / 192), size=20000)
    estimates = []
    samples = []
    for name, data, ix in [
        ("reserved-N", rows[128:, :1], slice(128, None)),
        ("siblings", rows[:, 1:], slice(None)),
    ]:
        a = summary(data, np.ones((1, len(data))))[0]
        b = summary(data, allw[:, ix])
        estimates.extend(a[:6])
        samples.append(b[:, :6])
        print(name, "log s / log sum MSE ratio, MSE s E sum", np.round(a[6:], 6))
        r = data.reshape(-1, data.shape[-1])
        for mask in (r[:, 0] >= 100, r[:, 0] < 100):
            for polarity in [1, 0]:
                x = r[mask & (r[:, 2] == polarity)]
                print("high", bool((r[mask, 0] >= 100).all()), "E+", polarity, "n", len(x))
                if not len(x):
                    continue
                v = x.mean(0)
                print(
                    "median s, frac, retention, losses R and nonR, gain, change, margin, acc, active",
                    np.round(
                        np.r_[
                            np.median(x[:, 0]),
                            v[4],
                            v[6] / v[5],
                            v[7:11],
                            v[11] / (v[7] + v[8]),
                            v[12:14],
                        ],
                        5,
                    ),
                )
    v = np.array(estimates)
    draws = np.hstack(samples)
    sd = draws.std(0, ddof=1)
    ok = sd > 1e-10
    crit = np.quantile(np.max(abs((draws[:, ok] - v[ok]) / sd[ok]), 1), 0.95)
    print("E match, i=E high, high retention, high−low retention, energy difference, s/E MSE")
    print("critical", crit, "zero boot sd", np.where(~ok)[0], "no inferential band there")
    print(np.c_[v, v - crit * sd, v + crit * sd].round(6))


def groups(r, mse, scores, split):
    for sl in GROUPS:
        a = r[sl, -1]
        m = mse[sl, -1]
        q = scores[sl, -1]
        z = split[sl, 0]
        energy = a[:, 1] / a[:, 0]
        loss = q[:, 0, 1] - q[:, 1, 1]
        print(
            "median energy, median damage, slope vs damage rho",
            np.round([np.median(energy), np.median(loss), spearmanr(a[:, 4], loss).statistic], 6),
        )
        print(
            "n, median s, N energy>.5, median hinge rel MSE, half retention, D shares full/excl last/top gap"
        )
        for sel in (a[:, 4] >= 0, a[:, 4] < 100, a[:, 4] >= 100, a[:, 0] < np.quantile(a[:, 0], 0.9)):
            p = z[sel].mean(0)
            print(
                sel.sum(),
                np.round(
                    np.r_[
                        np.median(a[sel, 4]),
                        (energy[sel] > 0.5).sum(),
                        np.median(m[sel, 1] / m[sel, 0]),
                        q[sel, 2, 2].sum() / q[sel, 0, 2].sum(),
                        p[1, [0, 21, 22]] / p[0, 0],
                    ],
                    6,
                ),
            )


def generate(full):
    w = q.weights()
    a = np.arange(16, 192) if full else np.array([16, 191])
    b = np.arange(304) if full else np.array([0, 175, 176, 303])
    c = np.arange(192) if full else np.array([0, 128, 191])
    ws = models()
    s, t, u = map(np.stack, zip(*(calibration(w, i, 4096) for i in a)))
    z, norm, total, freq, energy = map(np.stack, zip(*(trial(ws[i], i, 4096) for i in b)))
    edits = []
    for i in b:
        x = np.random.default_rng([5217000, i]).standard_normal((8192, 10))
        edits.extend(edit(theta, x, i % 16 == 0) for theta in ws[i])
    raw, mse, actual = (np.stack(y).reshape(len(b), len(ages), *np.shape(y[0])) for y in zip(*edits))
    data = dict(
        s=s,
        t=t,
        u=u,
        z=z,
        norm=norm,
        total=total,
        freq=freq,
        energy=energy,
        raw=raw,
        mse=mse,
        actual=actual,
        polarity=acquire(c),
    )
    return data, dict.fromkeys(("s", "t", "u"), a - 16) | {"polarity": c}, b


if __name__ == "__main__":
    if "--generate" in sys.argv:
        np.savez_compressed(FILE, **generate(True)[0])
    with np.load(FILE) as data:
        if "--verify" in sys.argv or "--verify-all" in sys.argv:
            computed, ids, b = generate("--verify-all" in sys.argv)
            for name, value in computed.items():
                np.testing.assert_allclose(value, data[name][ids.get(name, b)], rtol=1e-10, atol=1e-10)
            print("verified", len(b), "starts and", len(ids["polarity"]), "sibling groups")
        else:
            calibration_report(data["s"], data["t"], data["u"])
            scale_report([data[k] for k in ("z", "norm", "total", "freq", "energy")])
            args = data["raw"], data["mse"], data["actual"]
            edit_report(*args)
            groups(*args, data["z"])
            polarity_report(data["polarity"])
