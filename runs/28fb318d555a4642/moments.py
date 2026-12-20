"""Projection forecasts on iid calibration histories, independent of replicated layouts."""
from time import process_time
from pathlib import Path
import sys
import numpy as np

from az.native import F64, INT, kernel
from design import CAPS, DONORS, HERE, N, POWERS, R, TEST, TMP, h, histories, schedule_control


def inner(u, y, m):
    """(m-1) times the covariance for two different repeats, all ten axes jointly."""
    if m == 1:
        return 0.
    assert 1 < m <= 8
    n = y.shape[-1]
    fn = kernel(str(HERE / 'pairs.cpp'), 'product', (INT, INT, INT, F64, F64, F64),
                '-march=native', '-fopenmp-simd')
    result = np.empty(len(u))
    fn(len(u), n, m, np.ascontiguousarray(u), np.ascontiguousarray(y), result)
    return (m-1) * (m/(m-1))**10 * result.mean()


def axes(u, y, m):
    """Return independent estimates of P_m-P0 and the group average of P_mL-P_m."""
    l = len(u)
    q = l*m
    coarse = np.empty((2, l, m, 10))
    shared = np.empty((2, q, 10))
    total = np.empty(10)
    offset = np.arange(2*l).reshape(l, 2, 1)*q
    for j in range(10):
        ix = (u[..., j] * q).astype(np.int64) + offset
        f = np.bincount(ix.ravel(), y.ravel(), minlength=2*l*q).reshape(l, 2, q) * q
        c = f.reshape(l, 2, m, l).mean(-1)
        coarse[..., j] = c.transpose(1, 0, 2)
        shared[..., j] = f.mean(0) - c.mean(0).repeat(l, axis=1)
        total[j] = np.mean(f[:, 0]*f[:, 1])
    return (coarse, shared), total


def dot(a, b):
    return np.mean(a[0]*b[0], axis=(0, 1)) + np.mean(a[1]*b[1], axis=0)


def group(u, f, m, keep=False):
    l = len(u)
    n = f.shape[-1]
    y = (f - f.mean(-1, keepdims=True))/(n-1)
    a, total = axes(u, y, m)
    c, d = a
    coarse = np.mean(c[0]*c[1], axis=(0, 1))
    shared = np.mean(d[0]*d[1], axis=0)
    fine = total - coarse
    pair = (l*shared-fine)/(l-1) if l > 1 else np.zeros(10)
    q = l*m
    common = np.mean(c[0].mean(0)*c[1].mean(0), axis=0) + shared
    global_pair = (q*common-total)/(q-1) if q > 1 else np.zeros(10)
    v = f.var(-1, ddof=1).mean()
    mu = f.mean(-1)
    b = np.mean(np.prod(mu-mu.mean(0), axis=1))
    w = inner(u, y, m)
    report = dict(v=v, between=b, coarse=coarse, shared=shared, fine=fine, pair=pair,
                  common=common, inner=w, remainder=v/(m*(l-1)) if l > 1 else 0.,
                  global_bound=v/(q-1) if q > 1 else 0.)
    risks = dict(random=v+b, iid=v, coarse=v+w, gap=v-coarse[1]-pair[1],
                 nested=v+w-pair.sum(), **{'global': v-global_pair.sum()})
    if keep:
        return risks, report, a
    return risks, report


def label_projection(rate, m, p):
    """Exact main effects of f=t*sum_b q_b e_b for three constant band error rates."""
    def table(e, bins):
        b, d, a = e.T
        x = np.linspace(0., 1., bins+1)**p
        avg = e.mean(1)
        integral = np.outer(d, x) + np.outer((a+b)/2-d, (1-(1-x)**1.5)*2/3)
        z = np.zeros((len(e), bins, 10))
        z[..., 1] = np.diff(integral, axis=1)*bins - avg[:, None]
        z[..., 2] = np.outer((b-a)*2/3, (np.arange(bins)+.5)/bins-.5)
        return z
    c = table(rate, m)
    d = table(rate.mean(0, keepdims=True), m*R)[0] - c.mean(0).repeat(R, axis=0)
    return c, d


def transfer(a, e, p, donor):
    fit, test = ([s[h].copy() for s in a] for h in range(2))
    for x in fit:
        x[..., 3:] = 0
    c, d = fit
    k = h.BASE_K
    by_k = np.stack([c[k == i].mean(0) for i in range(8)])
    sham = np.zeros_like(c)
    for i in range(8):
        sham[k == i] = np.roll(c[k == i], 1, axis=0)
    controls = dict(own=fit, template=donor, band=label_projection(e, 8, p),
                    constant=label_projection(np.full_like(e, e.mean()), 8, p),
                    exchange=(c.mean(0, keepdims=True), d), by_k=(by_k[k], d), sham=(sham, d),
                    transferable=(donor[0].mean(0, keepdims=True), donor[1]), role=(0., 0.))
    return {key: (2*dot(pred, test) - dot(pred, pred)).sum() if key != 'role' else 0.
            for key, pred in controls.items()}


def allocation(u, f, counts):
    total = np.zeros(5)
    for m in np.unique(counts):
        ix = counts[h.BASE_K] == m
        risk, r = group(u[ix], f[ix], int(m))
        total += ix.sum()/(R**2*m)*np.array([risk["nested"], r["remainder"], r["v"],
                                              r["inner"], -r["pair"].sum()])
    return total


def project(i, donor=None, n=N, seed=5521000):
    t0 = process_time()
    u = histories(i, n, seed)
    templates, out = {}, {}
    for p in POWERS:
        with np.load(TMP / f"rows-{i}-{p}.npz") as z:
            f, e, price = z["f"], z["e"][:, 0], z["price"]
        risk, r, a = group(u, f, 8, True)
        if donor is None:
            templates[p] = []
            for s in a:
                v = s.mean(0)
                v[..., 3:] = 0
                templates[p].append(v)
            continue
        out.update({f'fit-{p}-{name}': x for name, x in transfer(a, e, p, donor[p]).items()})
        out[f"role-{p}"] = np.stack([f.mean((1, 2)), f.var(-1, ddof=1).mean(1), price])
        for m in (8, 1):
            if m == 1:
                risk, r = group(u, f, m)
            out.update({f'proj-{m}-{p}-{name}': x for name, x in r.items()})
            for mode, x in risk.items():
                if p == 1.:
                    if mode not in ("iid", "nested"):
                        continue
                    mode = 'flat' if mode == 'nested' else 'flat-iid'
                out[f"m{m}-{mode}"] = x/(R*m)
        if p == h.POWER:
            out["mean"] = f.mean()
            for cap in CAPS:
                for j, schedule in enumerate((h.schedule(cap, h.GC), schedule_control(cap))):
                    value = allocation(u, f, schedule)
                    out[f"b{cap}-{j}"] = value[0]
                    out[f"budget-{cap}-{j}"] = value
    print("projection", i, round(process_time()-t0, 3), flush=True)
    return out if donor is not None else templates


def stack(dicts):
    return {k: np.stack([x[k] for x in dicts]) for k in dicts[0]}


def forecast(indices=TEST):
    controls = [project(i) for i in DONORS]
    donor = {p: [np.mean([c[p][j] for c in controls], axis=0) for j in range(2)] for p in POWERS}
    return stack([project(i, donor) for i in indices])


if __name__ == "__main__":
    if sys.argv[1:] == ["pilot"]:
        donor = project(0)
        project(1, donor)
    else:
        np.savez(TMP / "forecast.npz", **forecast())
