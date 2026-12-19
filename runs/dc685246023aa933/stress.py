"""Post-hoc stress diagnosis, using only the previously sealed interventions."""
import sys
import time

import numpy as np

from design import ROOT, indices, layout
from exact import integer_line
from probe import direction, models, trace
from study import DOSES, arms, response, simple

RULES = ("all", "predict loss", "predict loss and no mask change", "small relative margin", "narrow interval")


def crossings(z, dz):
    # First positive zero of any affine component, per row.
    radius = np.divide(-z, dz, where=dz != 0, out=np.full_like(z, np.inf))
    return np.where(radius >= 0, radius, np.inf).min(axis=1)


def midpoint(w, d):
    hi = d["ints"][:, 0].mean(1)
    t, x, z = d["t"], d["x"], d["z"]
    mid = np.where(simple(d["ints"], d["u"]), hi, d["u"])
    a, r, o = w[:16], w[16:272].reshape(16, 16), w[272:].reshape(10, 16)
    scores, gates = trace(w, x, t, z, mid)
    dz = -direction(d["chosen"][0])*a
    safe = crossings(gates[0], dz)
    tangent = dz*(gates[0] > 0)
    for k, value in enumerate(gates[1:], 1):
        live = t+k < 10
        dz = tangent @ r.T
        safe = np.minimum(safe, np.where(live, crossings(value, dz), np.inf))
        tangent = np.where(live[:, None], dz*(value > 0), tangent)
    ds = tangent @ o.T
    idx = np.arange(len(t))
    m = scores[idx, t, None]-scores
    dm = ds[idx, t, None]-ds
    m[idx, t] = np.inf
    radius = crossings(m, dm)
    return mid, safe, m, dm, radius, m.min(1)/np.maximum(1e-30, np.ptp(scores, axis=1))


def record(w, d, i, dose, features):
    mid, safe, m, dm, radius, margin = features
    u, ints = d["u"], d["ints"]
    clean = simple(ints, u)
    ys = arms(w, d, dose, 0)
    g = response(ys, u)
    loses = ~((ys[0][:, :, 0] < mid[:, None]) & (mid[:, None] < ys[0][:, :, 1])).any(1)
    predicted = clean & (radius < dose)
    certified = predicted & (dose < safe)
    assert np.all(loses[certified])

    def same_count(x):
        idx = np.argsort(np.where(clean, x, np.inf), kind="stable")
        return np.argsort(idx) < predicted.sum()

    width = np.subtract(ints[:, 0, 1], ints[:, 0, 0], where=clean, out=np.zeros(len(g)))
    tests = np.stack((clean, predicted, certified, same_count(margin), same_count(width)))
    loss = np.maximum(-g, 0)
    values = np.column_stack((np.ones(len(g)), loses, g < -1e-10, loss, g))
    if i == 157 and dose == .04:
        challenge(w, d, g, features, predicted, certified, loses)
    return tests.astype(float) @ values


def challenge(w, d, g, features, flag, cert, loses):
    mid, safe, m, dm, radius, _ = features
    same = response(arms(w, d, .04, 1), d["u"])
    pair = np.all(d["chosen"][0] == [9, 7], axis=1)
    valid = pair & simple(d["ints"], d["u"])
    rival = (m+.04*dm).argmin(1)
    print("2160157 all path/abs same", g.mean(), abs(same).mean(),
          "pair 9,7 n/mean G/within-pair adverse rate/contribution to all-line gap",
          pair.sum(), g[pair].mean(), (g[pair] < 0).mean(), ((g-abs(same))*pair).mean())
    print("pair 9,7 clean, +d midpoint lost, predicted, certified",
          *[np.sum(valid & v) for v in (True, loses, flag, cert)])
    k = np.argmin(np.where(valid, g, np.inf))
    j = rival[k]
    x, t, u = (d[p][k] for p in ("x", "t", "u"))
    print("most adverse clean 9,7 index/t and x with zero for X", k, t, x)
    print("midpoint/rival/margin/slope/first rival zero/first gate zero", mid[k], j, m[k,j], dm[k,j], radius[k], safe[k])
    print("predicted and actual G", d["slopes"][0, 0, k]*.04, g[k])
    for shift in (0., .04, -.04):
        v = np.zeros(16)
        v[9], v[7] = shift, -shift
        bounds = integer_line(w, x, int(t), u, v)
        print("exact endpoints rounded at shift", shift, np.asarray(bounds, dtype=float))


def report(table, dose, boot):
    print("Dose", dose, "clean base only, PCG64 5158004 model bootstrap pointwise 95%.")
    print("Counts flagged/+d loss at midpoint/negative G. Negative G precision,"
          " fraction of all adverse mass sum(-G)_+ captured [95%].")
    for j, name in enumerate(RULES):
        total = table[:, j].sum(0)
        draw = boot @ table[:, j]
        ci = np.quantile(draw[:, 3]/(boot @ table[:, 0, 3]), [.025, .975])
        print(f"{name:34s}", *total[:3].astype(int), round(total[2]/total[0], 6),
              round(total[3]/table[:, 0, 3].sum(), 6), ci)


def main(phase):
    start = time.process_time()
    s = np.load(ROOT/f"scores-{phase}.npz")
    diff = s["gain"][:, 1, 0] - s["magnitude"][:, 1, 1]
    print("Post hoc", phase, "model means path <= abs same at .04", s["init"][diff <= 0])
    w = models()
    result = []
    for i in indices(phase):
        with np.load(layout(phase, i)) as z:
            d = dict(z)
        feat = midpoint(w[i], d)
        result.append([record(w[i], d, i, dose, feat) for dose in DOSES])
    result = np.stack(result)
    n = len(result)
    boot = np.random.default_rng(5158004).multinomial(n, np.full(n, 1/n), size=20000).astype(float)
    for j, dose in enumerate(DOSES):
        report(result[:, j], dose, boot)
    print("stress CPU", round(time.process_time()-start, 3))


if __name__ == "__main__":
    main(sys.argv[1])
