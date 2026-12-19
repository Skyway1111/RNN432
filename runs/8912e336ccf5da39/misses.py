"""Localize the misses on rays credited with probability one. No forecast changes."""

import numpy as np
import report
from boundary import DST, PANEL, cohort, spec
from experiment import STRATA, oriented
from gap import geometry, multiplicity
from reference import NAMES, REF, SIGMAS, classify


def initial(w, f, p, q):
    h = np.zeros((len(f), 16))
    for v in f[:, :10].T:
        h = np.maximum(0.0, v[:, None] * w[0] + h @ w[1].T)
    y = np.repeat(h @ w[2].T, 2, 0)
    up = np.repeat(f[:, 13] > 0, 2)
    cut = np.ptp(y, axis=1) * np.where(~up & (p < q), 0.01, 0.02)
    lead = np.diff(np.sort(y)[:, -2:], axis=1).ravel()
    ids = np.flatnonzero((y.argmax(1) == q) & (lead > cut))
    return ids, lead[ids] / cut[ids]


def at(w, f, x, p, q, ids, k):
    n = len(ids)
    z = np.zeros((10, 8 * ((n + 7) // 8)))
    z[:, :n] = x[ids].T
    z[p[ids], np.arange(n)] = f[ids // 2, 14 + k]
    z[q[ids], np.arange(n)] = f[ids // 2, 17 + k]
    return classify(w, z, True)[1][:n]


def location(a, s, data):
    raw = data[f"c{a}"]
    g = data[f"g{a}"]
    f, r = geometry(multiplicity(spec(a)[2][-1]))
    x, p, q = oriented(f)
    up = np.repeat(f[:, 13] > 0, 2)
    rows = []
    for b in range(len(raw)):
        total = None
        for j, w in cohort(a, b, s):
            if j >= raw.shape[1]:
                break
            ids, size = initial(w, f, p, q)
            z2 = at(w, f, x, p, q, ids, 2)
            z3 = at(w, f, x, p, q, ids, 3)
            observed = 1 - raw[b, j].mean(0)[ids] / STRATA
            np.testing.assert_allclose(observed.sum() / len(x), g[b, j, 3], atol=1e-15)
            h, l = p[ids], q[ids]
            isup = up[ids]
            m = z2 != l
            t = z3 != l
            mask = np.stack(
                [
                    np.ones(len(ids), bool),
                    size < 2,
                    size >= 4,
                    ~isup & (h < l),
                    ~isup & (h > l),
                    isup & (h < l),
                    isup & (h > l),
                    h == 9,
                    l == 9,
                    m,
                    t,
                    m | t,
                    t & ~m,
                    z3 == h,
                ]
            )
            x0 = np.stack([mask.sum(1), mask @ observed], 1)
            total = x0 if total is None else total + x0
        rows.append(total)
    return np.array(rows)


def raw_d():
    src, data = report.load()
    counts = data["cond"].astype(float) / STRATA
    p = data["truth"][:, :, : counts.shape[2]] / (REF // 2)
    q = counts.mean(-1)
    v = p.mean(-1)
    base = v * (1 - v) * REF / (REF - 1) / 2500
    context = np.prod(q - p, axis=-1)
    extra = (q.mean(-1) - np.prod(counts, axis=3).mean(-1)) / counts.shape[-1]
    y = src["y"][:, :, : counts.shape[2], -1, 0]
    gap = np.prod(y[..., None] - p, axis=-1)
    z = report.resample(np.stack([gap, context + extra, base], axis=-1))
    print(
        "Main 7.2M first 128/base. gap and single-D MSE vs full cap iid, then gap/single-D, all pointwise 95%"
    )
    for s, sigma in enumerate(SIGMAS):
        x, y, d = z[:, -1, s].T
        print(sigma, *[report.fmt(report.band(v)) for v in (x / d, y / d, x / y)])


if __name__ == "__main__":
    raw_d()
    obs = [np.load(DST / f"probe{s}.npz") for s in range(2)]
    print(
        "Descriptive only. Secure tie winners. Size, mass of missed predictions, then percent of cases/percent of missed mass."
    )
    print(
        "Columns lead <2x threshold, >=4x, M before/after S on lower, M before/after S on upper, M last, S last, loses at knot2, knot3, either, only3, M wins at 3"
    )
    for a in PANEL:
        for s, sigma in enumerate(SIGMAS):
            z = location(a, s, obs[s])
            for b in [*range(6), -1] if not a else [-1]:
                x = z[b] if b >= 0 else z.sum(0)
                print(
                    sigma,
                    a,
                    NAMES[b] if b >= 0 else "all",
                    int(x[0, 0]),
                    round(x[0, 1], 3),
                    *["%.1f/%.1f" % tuple(t) for t in 100 * x[1:] / x[0]],
                )
