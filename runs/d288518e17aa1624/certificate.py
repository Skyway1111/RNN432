"""An exact bound on changed gate flags and a one-branch control."""
import numpy as np
from scipy.special import ndtr

from affine import answer, best_cut, compile_maps, prefix
from decoder import GROUPS, pulse, rng, state
from report import simultaneous, table

RULES = ("one0", "one2", "one3", "one3min", "pulse0", "pulse2", "pulse2min", "random2")


def select(q, lo, hi, k, optimal):
    left = np.where(q < (lo + hi) / 2, (q - lo).clip(min=0), 0.)
    right = np.where(q >= (lo + hi) / 2, (hi - q).clip(min=0), 0.)
    p = left + right
    if optimal:
        # For each allocation keep the longest intervals on each side.
        a = np.sort(left, axis=-1)[..., ::-1]
        b = np.sort(right, axis=-1)[..., ::-1]
        choices = a[..., :k+1] + b[..., k::-1]
        nleft = choices.argmin(-1)[..., None]
        keep = ((left > np.take_along_axis(a, nleft, -1)) |
                (right > np.take_along_axis(b, k - nleft, -1)))
    else:
        keep = np.zeros(p.shape, bool)
        if k:
            np.put_along_axis(keep, np.argsort(-p, axis=-1)[..., :k], True, axis=-1)
    assert (keep.sum(-1) <= k).all()
    bound = (np.where(keep, 0, left).max(-1) + np.where(keep, 0, right).max(-1)).sum(1)
    if optimal:
        np.testing.assert_allclose(bound, choices.min(-1).sum(1), atol=1.e-14)
    return keep, bound


def measure(w, i, panel):
    n = 4096
    x = rng(5519400 + i, 2 + panel).normal(size=(n, 10))
    a, r, o = w
    d = state(w, x[:, :-1]) @ r.T
    t = -d / a
    knots = ndtr(t)[:, None]
    ids = np.arange(n)
    det = pulse(w)
    random = rng(5519400 + i, 12 + panel).integers(len(a) - 1, size=n)
    random += random >= det
    drive = d + x[:, -1:] * a
    native = (drive.clip(min=0) @ o.T).argmax(1)
    wrong = native != x.argsort(1)[:, -2]
    results = []
    for unit, choices in ((None, [(0, False), (2, False), (3, False), (3, True)]),
                          (det, [(0, False), (2, False), (2, True)]), (random, [(2, False)])):
        if unit is None:
            lo = np.zeros((n, 1, 1))
            hi = np.ones_like(lo)
            side = np.zeros(n, dtype=int)
        else:
            c = ndtr(t[ids, unit])
            lo, hi = np.c_[np.zeros(n), c][:, :, None], np.c_[c, np.ones(n)][:, :, None]
            side = (x[:, -1] > t[ids, unit]).astype(int)
        mid = ((lo + hi) / 2)[ids, side]
        mask = (knots[:, 0] < mid) == (a > 0)
        for k, optimal in choices:
            keep, prob = select(knots, lo, hi, k, optimal)
            flags = np.where(keep[ids, side], drive > 0, mask)
            mismatch = np.any(flags != (drive > 0), axis=1)
            pred = (drive * flags @ o.T).argmax(1)
            loss = native != pred
            assert not np.any(loss & ~mismatch)
            results.append([loss.mean(), (loss & wrong).mean(), wrong.mean(), mismatch.mean(), prob.mean()])
    return np.array(results)


def report(rates):
    values = []
    for k in range(2):
        for tag, g in zip("AB", GROUPS):
            d = rates[k, g]
            x = d.mean(0)
            print("Panel", k, tag, "miss sameWrong observedFlagChange exactConditionalFlagChange")
            table(RULES, np.c_[x[:, 0], 1 - x[:, 1] / x[:, 2], x[:, 3:]])
            if k == 0:
                q = d[:, :, 0]
                contrasts = np.column_stack((q[:, 5], q[:, 2] - q[:, 5], q[:, 7] - q[:, 5],
                                             q[:, 5] - q[:, 6], d[:, 5, 3] - d[:, 5, 4]))
                denominators = np.ones_like(contrasts)
                denominators[:, 0] = q[:, 1]
                values.append((contrasts, denominators))
    ci, z = simultaneous(values, 5513008)
    print("Exploratory simultaneous 95%, 20k PCG64 5513008. z", round(z, 6))
    names = ("pulse2/one2", "one3-pulse2", "random2-pulse2", "pulse2-min", "flag observed-exact")
    table([f"{g} {k}" for g in "AB" for k in names], ci)


ABLATE = ("live pulse", "pick live only", "pick mask only", "shared pair", "both", "min flags")


def routing(w, i, panel):
    n = 4096
    x = rng(5519400 + i, 4 + panel).normal(size=(n, 10))
    a, r, o = w
    h = state(w, x[:, :-1]) @ r.T
    d = h + a * x[:, -1:]
    knots = ndtr(-h / a)
    p = pulse(w)
    threshold = knots[:, p:p+1]
    ids = np.arange(n)
    native = (d.clip(min=0) @ o.T).argmax(1)
    wrong = native != x.argsort(1)[:, -2]
    def candidates(t):
        return (np.minimum(knots, t - knots).clip(min=0),
                np.minimum(knots - t, 1 - knots).clip(min=0))
    def side(t):
        high = ndtr(x[:, -1:]) > t
        left, right = candidates(t)
        mid = (t + high) / 2
        return ((knots < mid) == (a > 0)), np.where(high, right, left)

    alt = best_cut(knots)
    mask, local = side(threshold)
    other, optimal = side(knots[ids, alt, None])
    pooled = np.minimum(knots, 1 - knots)
    pooled[:, p] = -1
    total = sum(candidates(threshold))
    result = []
    for branch, (f, risk) in enumerate(((h > 0, pooled), (h > 0, local), (mask, pooled),
                                        (mask, total), (mask, local), (other, optimal))):
        keep = f.copy()
        # The selector bit already determines the detector exactly.
        if branch < len(ABLATE) - 1:
            keep[:, p] = d[:, p] > 0
        ix = np.argsort(-risk, axis=1)[:, :2]
        keep[ids[:, None], ix] = d[ids[:, None], ix] > 0
        pred = (d * keep @ o.T).argmax(1)
        mismatch = pred != native
        result.append([mismatch.mean(), wrong.mean(), (mismatch & wrong).mean(),
                       np.sum(keep != (d > 0), 1).mean(), np.mean(alt == p)])
    return np.array(result)


def routing_report(rates):
    values = []
    for k in range(2):
        for tag, g in zip("AB", GROUPS):
            rows = rates[k, g]
            x = rows.mean(0)
            print(k, tag, "min selects pulse", round(x[0, 4], 6), "miss sameWrong meanFlagChanges")
            table(ABLATE, np.c_[x[:, 0], 1-x[:, 2] / x[:, 1], x[:, 3]])
            if k == 0:
                diff = rows[:, [0, 1, 2, 3, 5], 0] - rows[:, 4:5, 0]
                values.append((diff, np.ones_like(diff)))
    ci, z = simultaneous(values, 5513009)
    print("Exploratory simultaneous excess misses over both 95% PCG64 5513009 20k. z", round(z, 6))
    table([f"{g} {k}" for g in "AB" for k in (*ABLATE[:4], ABLATE[-1])], ci)

def compiled(w, j, panel):
    x = rng(5519400 + j, 4 + panel).normal(size=(4096, 10))
    mem = prefix(w, x[:, :-1], min_flags=True)
    program = compile_maps(w, mem, 2)
    y = answer(w, program, x[:, -1])
    native = ((mem[1] + w[0] * x[:, -1:]).clip(min=0) @ w[2].T).argmax(1)
    truth = np.argpartition(x, -2)[:, -2]
    rank = np.minimum((x[:, :-1] > x[:, -1:]).sum(1), 2)
    flags = (np.ones(len(x), bool), native == y, native != truth, (native == y) & (native != truth),
             y == truth, native == truth)
    return np.array([np.bincount(rank, f, minlength=3) for f in flags]).T


def compiled_report(rows):
    values = []
    for panel in range(2):
        for tag, g in zip("AB", GROUPS):
            m = rows[panel, g]
            d = np.concatenate([m.sum(1, keepdims=True), m], 1)
            x = d.sum(0)
            print(panel, tag, "n native errors agreement sameWrong task nativeTask")
            table(("all", "H", "M", "L"), np.c_[x[:, 0], x[:, 2], x[:, 1] / x[:, 0],
                  x[:, 3] / x[:, 2], x[:, 4:] / x[:, 0:1]])
            if panel == 0:
                values.append((d[:, :, [1, 3]].reshape(len(d), -1), d[:, :, [0, 2]].reshape(len(d), -1)))
    ci, z = simultaneous(values, 5513010)
    print("Exploratory 20k simultaneous 95%, PCG64 5513010. z", round(z, 6))
    table([f"{g} {k} {m}" for g in "AB" for k in ("all", "H", "M", "L") for m in ("agree", "sameWrong")], ci)
