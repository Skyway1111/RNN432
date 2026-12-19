"""Split the observed boundary slope by replacing only the focal input."""

import numpy as np
from scipy.special import ndtr

from az.field import unpack
from challenge import boundary, factor, inputs, quartet
from fresh import LABELS, SEEDS, cases
from scores import forward, nets, stat
from study import fmt


def split(n, test, anchor, logits):
    xs, (i, a, b, _) = test
    total, other = 0, 0
    for x, sign in zip(xs, (-1, 1, 1, -1)):
        z = logits(x)
        total += sign * (z[i, a] - z[i, b])
        for slot, direction in ((a, sign), (b, -sign)):
            v = x.copy()
            v[i, slot] = anchor
            z = logits(v)
            other += direction * (z[i, slot] - z.mean(1))
    return np.array([total, other]) * (factor(n) / 2)


def smoke():
    n, count = 10, 1024
    rng = np.random.default_rng(872999)
    anchor = inputs(rng.random(count))
    test = quartet(n, count, 872999)
    A = rng.normal(size=(n, n))
    null = split(n, test, anchor, lambda x: np.sin(x) @ A)

    def gain(x):
        u = ndtr(x)
        return u * (1 + u.sum(1, keepdims=True))

    d, o = split(n, test, anchor, gain)
    w = nets(n, (0,))[0, 0]

    def predict(x):
        return forward(x, w)

    t = split(n, test, anchor, predict)[0]
    ref = boundary(n, test, predict)[0]
    err = [abs(null).max(), abs(o - 2 * d / n).max(), abs(t - ref).max()]
    print("anchor pilot seed 872999 max residual additive, gain, independent D", *err)
    assert max(err) < 1e-13


def run(paths):
    smoke()
    n, count, small = 10, 65536, 8192
    times = (1024, 2048, 4096)
    model = list(cases())
    seeds = (913710, 913810)
    print("anchored n10 PCG64", *seeds, "anchor and RMS +1000. Archive 65536, fresh first 8192.")
    print("archive s t D SE other SE direct SE direct-.6D SE other-.2D SE normalized_direct SE")
    fresh = np.empty((2, len(times), len(LABELS), len(SEEDS), 6))
    for panel, seed in enumerate(seeds):
        test = quartet(n, count, seed)
        rng = np.random.default_rng(seed + 1000)
        anchor = inputs(rng.random(count))
        x = rng.standard_normal((small, n))
        sub = [v[:small] for v in test[0]], [v[:small] for v in test[1]]

        def check(w, data, token):
            d, o = split(n, data, token, lambda x: forward(x, w))
            value = d - o
            rms = np.sqrt(forward(x, w).var(1).mean())
            return np.array([d, o, value, value - 0.6 * d, o - 0.2 * d, value / rms])

        rows = {t: 0 for t in times}
        print("archive anchor panel", seed)
        for (s, t), w in nets(n, times).items():
            v = check(w, test, anchor)
            rows[t] += v / 5
            print(s, t, fmt(np.ravel([stat(a) for a in v])))
        for t, v in rows.items():
            print("anchor archive mean", t, fmt(np.ravel([stat(a) for a in v])))
        for j, t in enumerate(times):
            for k, tag in enumerate(LABELS):
                for i, theta in enumerate(paths[:, model.index((t, tag))]):
                    fresh[panel, j, k, i] = check(unpack(theta, 16, 10), sub, anchor[:small]).mean(1)
    print("anchor fresh bootstrap 913900 over 32 starts, conditional on panels. Columns as above, mean lo95 hi95.")
    idx = np.random.default_rng(913900).integers(32, size=(10000, 32))

    def interval(x):
        a, b = np.quantile(x[idx].mean(1), [0.025, 0.975])
        return x.mean(), a, b

    for t, group in zip(times, fresh.mean(0)):
        for tag, values in zip(LABELS, group):
            print("anchor fresh", t, tag, fmt(np.ravel([interval(v) for v in values.T])))
        print("anchor fresh direct/RMS N-Q", t, fmt(interval(group[0, :, -1] - group[3, :, -1])))
