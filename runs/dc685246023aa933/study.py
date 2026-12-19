"""Apply precommitted shifts. Keep one row of paired sufficient statistics per model."""
import sys
import time

import numpy as np

from design import FAMILIES, ROOT, ROUTES, indices, layout, verify
from probe import direction, mass, models, sweep, trace

DOSES = (.01, .04)
NAMES = FAMILIES + tuple("row_"+k for k in ROUTES)
CASES = ("none", "other", "topology", "rival", "arrival", "suffix", "smooth")


def simple(y, u):
    return ((np.isfinite(y[:, :, 0]).sum(1) == 1) & np.isfinite(y[:, 0, 1])
            & (y[:, 0, 0] > u))


def arms(w, d, eps, k):
    x, t, u, z = (d[j] for j in ("x", "t", "u", "z"))
    if k < len(FAMILIES):
        v = direction(d["chosen"][k], k == 1)
        return [sweep(w, x, t, u, z-s*eps*v*w[:16]) for s in (1, -1)]
    source = FAMILIES.index("position") if NAMES[k] == "row_position" else 0
    v = direction(d["chosen"][source])
    signs = np.ascontiguousarray(d["signs"][k-len(FAMILIES)], dtype=float)
    step = eps*v*w[:16]
    return [sweep(w, x, t, u, z-s*step, z+s*step, signs) for s in (1, -1)]


def response(y, u, cut=None):
    a, b = (mass(z, u, cut) for z in y)
    return (a-b)*.5


def failure_class(w, d, moved, eps):
    # Priority partitions changed cases. An earlier difference may coexist with later ones.
    ints, x, t, u, z = (d[k] for k in ("ints", "x", "t", "u", "z"))
    base = simple(ints, u)
    stable = base & simple(moved[0], u) & simple(moved[1], u)
    case = np.where(np.isfinite(ints[:, 0, 0]), np.where(base, 2, 1), 0)
    hit = np.flatnonzero(stable)
    case[hit] = 6
    offset = eps*direction(d["chosen"][0][hit])*w[:16]
    for side in (0, 1):
        def identify(y, shift):
            scores, gates = trace(w, x[hit], t[hit], z[hit]+shift, y[hit, 0, side])
            scores[np.arange(len(hit)), t[hit]] = -np.inf
            masks = (np.stack(gates, axis=1) > 0)
            return scores.argmax(1), masks
        rival, gate = identify(ints, 0.)
        for y, shift in zip(moved, (-offset, offset)):
            new, alt = identify(y, shift)
            flips = np.any(gate != alt, axis=2) & (t[hit, None]+np.arange(8) < 10)
            kind = np.select((new != rival, flips[:, 0], flips.any(1)), (3, 4, 5), 6)
            case[hit] = np.minimum(case[hit], kind)
    return case


def evaluate(w, d, eps):
    t, u, ints = d["t"], d["u"], d["ints"]
    g, focus = [], []
    for k in range(len(NAMES)):
        y = arms(w, d, eps, k)
        g.append(response(y, u))
        if k < 2:
            focus.append(y)
    g = np.stack(g)
    assert np.isfinite(g).all() and np.max(abs(g)) <= .5+1e-12
    path, same = g[:2]
    pred = (eps*d["slopes"]).clip(-.5, .5)
    err = abs(pred - g[None, :3])
    delta = abs(g[:3])
    p0 = mass(ints, u)
    cap = ((p0+pred[0]).clip(0, 1)-(p0-pred[0]).clip(0, 1))/2
    r = dict(gain=g.mean(1), magnitude=abs(g).mean(1),
             point_wins=(path[None, :] > abs(g)+1e-12).mean(1),
             adverse=(g < -1e-12).mean(1), pred=pred.mean(2),
             mae=err.mean(2), zero=delta.mean(1), bounded=abs(cap-g[:3]).mean(1),
             active=(delta > 1e-10).mean(1),
             signs=((delta > 1e-10) & (pred[0]*g[:3] > 0)).mean(1),
             row_prediction=np.minimum(.5, np.maximum(-.5, eps*d["dispatch"])).mean(1),
             timing=np.stack([((t == k)*g).mean(1) for k in range(2, 9)]),
             timing_abs=np.stack([((t == k)*abs(g)).mean(1) for k in range(2, 9)]))
    case = failure_class(w, d, focus[0], eps)
    r["case"] = np.stack([np.bincount(case, weights=v, minlength=len(CASES))/len(t)
                          for v in (np.ones(len(t)), err[0, 0], abs(path))])
    r["new"] = np.mean((case == 0) & (abs(path) > 1e-10))

    clean = case >= 2
    mid = ints[:, 0].mean(axis=1)
    low, slo = [response(y, u, mid) for y in focus]
    high, shi = path-low, same-slo
    sep = abs(slo)+abs(shi)-abs(same)
    inside = low-abs(slo)+high-abs(shi)
    np.testing.assert_allclose((sep+inside)[clean], (path-abs(same))[clean], atol=1e-12)
    lt, ht = (eps*d["edge"]).clip(-.5, .5)
    unchanged = case >= 3
    r["edges"] = np.array([(clean*v).mean() for v in (
        low, high, abs(slo), abs(shi), inside, sep, path-abs(same),
        (low > 1e-10) & (high > 1e-10), lt, ht, abs(lt-low), abs(ht-high),
        abs(low), abs(high), (lt > 0) & (ht > 0))])
    m = np.zeros((2, 4))
    # Conditional-mass changes above use all clean bases, including vanished or new intervals.
    for side, obs in enumerate((low, high)):
        sign = 2*side-1
        plus, minus = (y[unchanged, 0, side] for y in focus[0])
        shift = sign*(plus-minus)/2
        m[side] = [shift.sum(), abs(shift).sum(), (shift > 1e-10).sum(),
                   (abs(obs[unchanged]) > 1e-10).sum()]
    r["location"] = m/len(t)
    arm = np.stack([mass(y, u) for y in focus[0]])
    r["unilateral"] = np.array([(arm[0]-p0).mean(), (p0-arm[1]).mean(),
                                (arm[0] < p0-1e-10).mean(), (arm[1] > p0+1e-10).mean()])
    return r


def summarize(w, d):
    ends = np.isfinite(d["ints"][:, :, 0]).sum(1)
    c = d["chosen"]
    detector = c[FAMILIES.index("pulse"), :, 0]
    natural = {
        "shape": np.array([(ends == 0).mean(), (ends > 1).mean(),
                           simple(d["ints"], d["u"]).mean(),
                           (d["source"][:, 0] == d["source"][:, 1]).mean()]),
        "slot": np.bincount(d["t"], minlength=9)[2:]/len(ends),
        "pulse": np.array([(c[0, :, k] == detector).mean() for k in (0, 1)]
                          + [(d["detector"] > 0).mean(), (d["detector"] < 0).mean()]),
        "matches": np.all(c == c[0], axis=2).mean(axis=1),
        "opponents": np.array([((d["alpha"] < 0).sum(1) > 0).mean(),
                               (d["alpha"] < 0).sum(1).mean(),
                               (d["alpha"] > 0).sum(1).mean()])}
    both = [evaluate(w, d, dose) for dose in DOSES]
    return {**natural, **{k: np.stack([x[k] for x in both]) for k in both[0]}}


def run(phase):
    start = time.process_time()
    verify(phase)
    scores, w = [], models()
    for i in indices(phase):
        with np.load(layout(phase, i)) as z:
            scores.append(summarize(w[i], dict(z)))
        if len(scores) % 32 == 0:
            print("completed", len(scores), "starts CPU", round(time.process_time()-start, 3), flush=True)
    np.savez_compressed(ROOT/f"scores-{phase}.npz", init=2160000+np.array(list(indices(phase))),
                        **{k: np.stack([v[k] for v in scores]) for k in scores[0]})
    print("trial CPU", round(time.process_time()-start, 3), flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
