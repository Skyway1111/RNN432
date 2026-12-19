"""Exploratory fresh panel: Is the nominated switch needed for the two endpoint wins?"""
import resource
import sys
import time

import numpy as np

from estimate import REPEAT
from forecast import batched, center, ranks
from measure import forward, subset, truth
from report import B, mean, show
from trial import BOOT, COPIES, HERE, NAMES, SIGMAS, inputs, weights

GROUPS = ("W", "WO", "O", "E", "WE", "tiePair", "preE", "atE", "postE", "singleE", "multiE",
          "matchE", "missE", "wrongRankE", "openE", "closeE", "feasibleE")
FIELDS = ("n", "correct", "late", "oldMissRightRank", "oldMissWrongRank", "event", "match", "nearMatch",
          "edit", "rawSham", "fixed", "broken", "identifiedFixed", "sideFlip", "needed", "neededPair",
          "neededSham", "neededLever", "neededNear", "oppositeSide", "neededFeasible", "bothCausal",
          "identifiedBoth", "massW", "signed", "signOK")


def direction(w, x, q, site):
    """Precommit the side and original mask for both picks before class readout."""
    z, v, _, _ = center(w, x, q)
    a = np.arange(len(x))[:, None]
    i = site[:, :2]
    z, v = (u.reshape(-1, 160)[a, i] for u in (z, v))
    return np.where(z*v < 0, 1, -1), z > 0


def perturb(w, x, site, dose, q, k, compare=False):
    """Signed postactivation change at the selected site and noiseless raw-matched alternatives."""
    n = np.arange(len(q))
    arms = 16 if compare else 1
    units = (site[:, None]+np.arange(arms)) % 16
    h = np.zeros((len(q), arms, 16))
    who = np.arange(arms)
    feasible = np.zeros_like(units, dtype=bool)
    for t, v in enumerate(x.T):
        h = np.maximum(h @ w.Wh.T + v[:, None, None]*w.Wi, 0)
        ix = np.flatnonzero(site//16 == t)
        if len(ix):
            at = ix[:, None], who, units[ix]
            h[at] += dose[ix, None]
            feasible[ix] = h[at] >= -1e-12
    out = h @ w.Wo.T
    pair = out[n, 0, q] > out[n, 0, k]
    return out.argmax(2) == q[:, None], pair, feasible


def disable(w, x, q, k, d, site, active, side, mask, compare):
    """Force the center ReLU branch on the predicted crossing side. If no actual flip, edit is zero."""
    n = np.arange(len(q))
    end = x.copy()
    end[n, q] += side*d
    h = np.zeros((len(q), 16))
    dose = np.zeros(len(q))
    for t, v in enumerate(end.T):
        z = h @ w.Wh.T + v[:, None]*w.Wi
        ix = np.flatnonzero((site//16 == t) & active)
        a = z[ix, site[ix] % 16]
        dose[ix] = mask[ix]*a-np.maximum(a, 0)
        h = np.maximum(z, 0)
    assert (dose <= 0).all()
    wins, pair, feasible = perturb(w, end, site, dose, q, k, compare)
    return ~wins, ~pair, feasible, dose


def panel(w, x):
    p0, q0, r0 = ranks(x)
    eligible = (q0 < p0) & (p0 >= 2)
    a, p, q, r = [v[eligible] for v in (x, p0, q0, r0)]
    f = batched(w, a, p, q, r)
    side, mask = direction(w, a, q, f["site"])
    kw = forward(w, x).argmax(1)
    k = kw[eligible]
    old = (k < p) & (k != q)
    keep = old | f["warn"]
    a, p, q, r, k, old, side, mask = (v[keep] for v in (a, p, q, r, k, old, side, mask))
    f = subset(f, keep)
    t = truth(w, a, p, q, r, k, f)
    e = t["full"] & old
    alert, hit, on = f["warn"], k == f["h"], f["on"]
    site, near = f["site"][:, :2].T
    m = (site == t["peak"]) & t["positive"] & on
    n = np.arange(len(a))
    edits = perturb(w, a, site, f["dose"][:, 0], q, k, True)[0]
    nom = edits[:, 0]
    match = e & m
    ablated = np.zeros((len(a), 16), dtype=bool)
    pair, near_off, flipped, opposite, feasible = np.zeros((5, len(a)), dtype=bool)
    equal = np.zeros(len(a))
    if e.any():
        ix = n[e]
        def knock(index, picked, valid, shams):
            return disable(w, a[ix], q[ix], k[ix], f["d"][ix], picked[ix], valid[ix],
                           side[ix, index], mask[ix, index], shams)
        bad, lost, ok, dose = knock(0, site, on, True)
        ablated[ix] = bad
        pair[ix] = lost
        flipped[ix] = dose < 0
        near_off[ix] = knock(1, near, f["dose"][:, 1] > 0, False)[0][:, 0]
        other = a[ix].copy()
        other[np.arange(len(ix)), q[ix]] -= side[ix, 0]*f["d"][ix]
        opposite[ix] = ~perturb(w, other, site[ix], dose, q[ix], k[ix])[0][:, 0]
        # For a central-off to future-on switch, clamping to zero respects nonnegativity.
        # Only compare against units able to take the same subtraction without crossing zero.
        valid = (dose < 0) & ~mask[ix, 0] & ok[:, 0] & ok[:, 1:].any(1)
        feasible[ix] = valid
        equal[ix[valid]] = (bad[valid, 1:] & ok[valid, 1:]).sum(1)/ok[valid, 1:].sum(1)
    need = ablated[:, 0]
    lever = ablated[n, (f["site"][:, 6]-site) % 16]
    sign = (abs(t["j"]) > 1e-8) & old
    before, at, after = [op(t["peak"]//16, p) & e for op in (np.less, np.equal, np.greater)]
    groups = np.stack((alert, alert & old, old, e, alert & e, t["tie"] & t["pair"] & old,
                       before, at, after, t["single"] & e, ~t["single"] & e, match, ~match & e,
                       ~hit & e, flipped & ~mask[:, 0], flipped & mask[:, 0], feasible))
    fields = np.stack((np.ones(len(a)), q == k, k >= p, old & ~e & hit, old & ~e & ~hit,
                       e, m, (near == t["peak"]) & t["positive"], nom, edits[:, 1:].mean(1),
                       (q != k) & nom, (q == k) & ~nom, match & nom, flipped, need, pair,
                       ablated[:, 1:].mean(1), lever, near_off, opposite, equal,
                       nom & need, match & nom & need, alert, sign, sign & (t["j"]*f["j"] > 0)))
    assert len(fields) == len(FIELDS) and len(groups) == len(GROUPS)
    z = groups.astype(float) @ fields.T
    assert z[0, 0] == z[0, 1:6].sum()
    return np.array([len(x), eligible.sum(), (kw != q0).sum()]), z


def run(b):
    start = time.perf_counter()
    raw = []
    for j, models in enumerate(weights(b)):
        x = inputs(b*COPIES+j, REPEAT)
        raw.append([panel(w, x) for w in models])
    counts = np.array([[v[0] for v in row] for row in raw])
    stats = np.array([[v[1] for v in row] for row in raw])
    total = [time.process_time(), time.perf_counter()-start, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/("necessity_"+NAMES[b]+".npz"), counts=counts, stats=stats, total=total)
    print("Necessity", NAMES[b], "CPU_s wall_s peak_KiB", *total, flush=True)


def report():
    print("Exploratory necessity after observing example and s0. Independent Gaussian repeat [", REPEAT,
          ",i], N=65536. No change to blind rule. W false alerts partitioned before interpreting E. "
          "On E force the predicted site's ReLU onto its central branch on the predicted crossing side. "
          "Negative hidden responses possible for center-on to off. Feasible subset only center-off "
          "with positive crossing and at least one same-layer alternative accepting identical subtraction "
          "without negative activation. Compare their mean. Opposite = subtract same dose on opposite endpoint.")
    print("Recheck | sigma base N W O E WE. W precision recall O residual sign accuracy. E site match "
          "G repair sham. Net W per million. Joint W+E+peak hit+G repair+necessary per million, /E.")
    print("False | W fractions center correct, late error, other old error k=h, other old error k!=h, E. "
          "Then E conditional on center wrong and on O. Diagnostics only.")
    print("Clamp | group n, G center repair, exact match, predicted side changed, q displaced by branch clamp "
          "vs all, vs k, equal negative sham, lever, near, opposite, G repair AND necessary, plus match. "
          "Paired necessary minus sham and lever. Feasible subset adds nonnegative sham and paired gap.")
    records, counts = [], []
    for b, name in enumerate(NAMES):
        with np.load(HERE/("necessity_"+name+".npz")) as z:
            print("Necessity", name, "CPU_s wall_s peak_KiB", *z["total"])
            counts.append(z["counts"])
            records.append(z["stats"])
    records, counts = np.stack(records), np.stack(counts)
    bs = np.random.default_rng(BOOT).multinomial(COPIES, np.full(COPIES, 1/COPIES), (B, len(NAMES)))
    bs = np.concatenate((np.ones_like(bs[:1]), bs)).astype(float)
    for s, sigma in enumerate(SIGMAS):
        for b, name in enumerate((*NAMES, "all")):
            sl = slice(None) if name == "all" else slice(b, b+1)
            weights0 = bs[:, sl].reshape(B+1, -1)
            n = weights0 @ counts[sl, :, s, 0].ravel()
            data = mean(weights0, records[sl, :, s].reshape(-1, len(GROUPS), len(FIELDS)))
            g = {k: dict(zip(FIELDS, a.T)) for k, a in zip(GROUPS, data.transpose(1, 0, 2))}
            w, o, e, we = (g[k] for k in ("W", "O", "E", "WE"))
            print("Recheck", sigma, name, int(n[0]), *(int(z["n"][0]) for z in (w, o, e, we)),
                  show(we["n"]/w["n"], we["n"]/e["n"], 1-g["WO"]["edit"]/o["n"],
                       o["signOK"]/o["signed"], e["match"]/e["n"], e["edit"]/e["n"],
                       e["rawSham"]/e["n"], 1e6*(w["fixed"]-w["broken"])/n,
                       1e6*we["identifiedBoth"]/n, we["identifiedBoth"]/e["n"]))
            if name != "all":
                continue
            print("False", sigma, show(*(w[k]/w["n"] for k in FIELDS[1:6]),
                                        we["n"]/(w["n"]-w["correct"]), we["n"]/g["WO"]["n"]))
            for key in GROUPS[3:]:
                if key == "tiePair":
                    continue
                z = g[key]
                show_fields = ("edit", "match", "sideFlip", "needed", "neededPair", "neededSham",
                               "neededLever", "neededNear", "oppositeSide", "bothCausal", "identifiedBoth")
                diff = [z["needed"]-z[k] for k in ("neededSham", "neededLever")]
                if key == "feasibleE":
                    diff += [z["neededFeasible"], z["needed"]-z["neededFeasible"]]
                print("Clamp", sigma, key, int(z["n"][0]), show(*(z[k]/z["n"] for k in show_fields),
                                                                *(v/z["n"] for v in diff)))
    print("Necessity report CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    if sys.argv[1] == "--report":
        report()
    elif sys.argv[1] == "--check":
        from az.model import load, noisy
        w = noisy(load("example"), .002, 1, 8177948)[0]
        x = inputs(0, 318221)
        x0 = x[3104:3105]
        p, q, r = ranks(x0)
        f = batched(w, x0, p, q, r)
        d, m = direction(w, x0, q, f["site"])
        bad, pair, _, dose = disable(w, x0, q, r, f["d"], f["site"][:, 0],
                                     f["on"], d[:, 0], m[:, 0], True)
        np.testing.assert_allclose(dose, -2*f["dose"][:, 0], atol=1e-10)
        assert bad[0, 0] and pair[0] and d[0, 0] == -1
        panel(w, x)
        print("PASS development sole gate, predicted side left, clamping removes 2U and loses q. "
              "Excluded Gaussian panel. CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)
    else:
        run(int(sys.argv[1]))
