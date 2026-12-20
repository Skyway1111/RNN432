"""Weight-only, prefix-dependent affine maps on each pulse side, with sparse hinge recovery."""

import numpy as np
from scipy.special import ndtr, ndtri

from decoder import GROUPS, Batch, counts, pulse, rng
from report import metrics, simultaneous, table

SEEDS = (5516500, 5517500)
RULES = ("median", "risk1", "risk2", "risk4", "mass", "jump", "moment", "wrong_sign", "uniform",
         "split1", "true_rank", "native")
SHIFT = ("all", "same branch", "other branch", "same rank")
LABELS = ("change", "predicted", "exact new", "exact both", "mass")


def predictors(w, batch, x, j):
    a, _, o = w
    b = batch
    threshold = -b.r / a
    t = threshold[:, j:j+1]
    high = b.x > t
    # Conditional probability is p/(hi-lo); denominator is common to all units.
    lo = np.where(high, ndtr(t), 0.)
    hi = np.where(high, 1., ndtr(t))
    mid = ndtri((lo + hi) / 2)
    assert np.isfinite(mid).all()
    mask = b.r + mid * a > 0
    u = mask * b.d
    residual = b.u - u
    assert (residual >= 0).all()
    base = u @ o.T
    jump = abs(a) * np.linalg.norm(o - o.mean(0), axis=0)
    cut = ndtr(threshold)
    p = np.minimum(cut - lo, hi - cut).clip(min=0)
    score = p * jump
    # E[|X-Ti| 1{wrong side}], before dividing by side mass.
    density = np.exp(-threshold ** 2 / 2) / np.sqrt(2 * np.pi)
    phi0 = np.where(high, density[:, j:j+1], 0.)
    phi1 = np.where(high, 0., density[:, j:j+1])
    moment = np.where(threshold < mid, threshold * p + density - phi0, phi1 - density - threshold * p)
    moment = np.where(p > 0, moment.clip(min=0) * jump, 0.)
    rank = np.argsort(-score, axis=1)
    ids = np.arange(len(x))
    top = rank[:, 0]
    def restore(k, sign=1):
        # Restore in activation space to preserve the first-class tie on dark cells.
        v = u.copy()
        rows = ids if k.ndim == 1 else ids[:, None]
        v[rows, k] = b.u[rows, k] if sign == 1 else u[rows, k] - residual[rows, k]
        return v @ o.T
    # Optional second split chooses the median again in the selected sub-interval.
    extra = cut[ids, top, None].clip(lo, hi)
    center = np.where(b.x > threshold[ids, top, None], (extra + hi) / 2, (lo + extra) / 2)
    split = b.d * ((b.r + ndtri(center) * a) > 0)
    s, m = np.sort(x[:, :-1], axis=1)[:, -2:].T
    quantiles = np.column_stack([np.zeros(len(x)), ndtr(s), ndtr(m), np.ones(len(x))])
    center = (quantiles[ids, 2 - b.rank] + quantiles[ids, 3 - b.rank]) / 2
    leaky = b.d * ((b.r + ndtri(center)[:, None] * a) > 0)
    out = [base, restore(top), restore(rank[:, :2]), restore(rank[:, :4]), restore(p.argmax(1)),
           restore(np.full(len(x), jump.argmax())), restore(moment.argmax(1)), restore(top, -1)]
    controls = np.stack([restore(np.full(len(x), k)) for k in range(len(a))])
    out += [controls, split @ o.T, leaky @ o.T, b.z]
    assert len(out) == len(RULES)
    if len(a) <= 4:
        np.testing.assert_array_equal(out[3], b.z)
    # Count crossings left out, excluding jumps with no centered score contrast.
    flip = (residual > 0) & (jump > 0)
    ordered = np.take_along_axis(flip, rank, axis=1)
    active = (p > 0) & (jump > 0)
    summary = [(flip.sum(1) == 0), active.sum(1), flip.sum(1), p.sum(1) / (hi - lo)[:, 0],
               (top == j), (p.max(1) > 0)]
    for k in (1, 2, 4):
        summary += [~ordered[:, k:].any(1), (active.sum(1) <= k)]
    return out, np.array(summary).mean(1)


def shift(x, y, u, v):
    target = x.win != y.win
    pred = u != v
    hit = target & (v == y.win) & pred
    exact = hit & (u == x.win)
    vals = np.stack([target, pred, hit, exact, np.ones(len(target), bool)], axis=1)
    take = np.array([np.ones(len(target), bool), x.mode == y.mode, x.mode != y.mode, x.rank == y.rank])
    return take.astype(float) @ vals


def sample(w, seed, n):
    j = pulse(w)
    x = rng(seed, 0).standard_normal((n, len(w[2])))
    y = x.copy()
    y[:, -1] = rng(seed, 1).standard_normal(n)
    start, end = Batch(w, x, j), Batch(w, y, j)
    orig, info = predictors(w, start, x, j)
    after, _ = predictors(w, end, y, j)
    wins, motion = [], []
    for z, v in zip(orig, after, strict=True):
        if z.ndim == 3:
            wins.append(np.mean([counts(start, row) for row in z], 0))
            motion.append(np.mean([shift(start, end, row.argmax(1), row2.argmax(1))
                                   for row, row2 in zip(z, v, strict=True)], 0))
        else:
            wins.append(counts(start, z))
            motion.append(shift(start, end, z.argmax(1), v.argmax(1)))
    np.testing.assert_array_equal(wins[-1][:, 0], wins[-1][:, 2])
    return np.stack(wins), np.stack(motion), info


def report(data):
    wins, motion, info = data
    values = []
    for panel in range(2):
        for group, k in zip((*GROUPS, slice(304, 309)), ("A", "B", "4x3")):
            w = wins[panel, group].sum(0)
            m = motion[panel, group].sum(0)
            print("Panel", panel, k, "all then H,M,L task agreement sameWrong/errors")
            table(RULES, np.column_stack([metrics(w[:, i])[:, :3] for i in range(4)]))
            print("Unchanged gates (fraction), mean candidate count, empirical and predicted #flips, top=pulse, "
                  "any risk, for k=1/2/4: no remaining flips, all candidates covered")
            print(info[panel, group].mean(0).round(6))
            print("Last redraw cases", SHIFT, "native change rates conditional on group", (m[0, :, 0] / m[0, :, 4]).round(6))
            print("F1 requiring both correct classes", SHIFT)
            table(RULES, 2 * m[:, :, 3] / (m[:, :, 0] + m[:, :, 1]))
            if panel == 0 and k != "4x3":
                y = wins[panel, group, :, 0, :]
                err = y[:, :, 0] - y[:, :, 2]
                same = y[:, :, 4]
                n = y[:, 0, 0]
                z = wins[panel, group, :, 2]
                num = [err[:, 0] - err[:, 1], err[:, 5] - err[:, 1], err[:, 8] - err[:, 1],
                       same[:, 1] - same[:, 0], err[:, 4] - err[:, 1], err[:, 1] - err[:, 9],
                       z[:, 1, 0] - z[:, 1, 2], err[:, 0], err[:, 1], err[:, 2], err[:, 3], err[:, 9]]
                den = [err[:, 0], n, n, y[:, 0, 3], n, n, err[:, 1], n, n, n, n, n]
                values.append((np.column_stack(num), np.column_stack(den)))
    ci, z = simultaneous(values, 5513004)
    labels = ("fraction removed", "gain vs jump", "gain vs uniform", "gain same wrong", "gain vs mass",
              "split1 vs risk1", "middle share left", "median miss", "risk1 miss", "risk2 miss", "risk4 miss", "split1 miss")
    print("Exploratory simultaneous 95% 20k learner PCG64 5513004, z", round(z, 6))
    table([f"{k} {l}" for k in "AB" for l in labels], ci)
    print("4x3 by seed. Agreement with native and same wrong fraction, median/risk1/risk2/risk4")
    for j in range(304, 309):
        print("s", j - 304, metrics(wins[0, j, :4, 0])[:, 1:3].reshape(-1).round(6))
