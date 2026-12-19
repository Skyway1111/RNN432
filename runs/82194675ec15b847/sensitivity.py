"""Independent one-token test. Enumerate positions where the old winner could flip."""
import sys

import numpy as np
from scipy.special import ndtr, ndtri

from az.panel import choices
import audit

N = 65536


def evaluate(ws, idx, n=N):
    rng = np.random.default_rng([5129300+int(idx >= 1000), idx % 1000])
    x = rng.standard_normal((n, 10))
    answers, y = choices(ws, x)
    initial, terminal = answers == y
    changed = initial != terminal
    answers, y, x = answers[:, changed], y[changed], x[changed]
    won = terminal[changed]
    wrong = np.where(won, answers[0], answers[1])
    sign = 2*won.astype(int)-1
    p, q, r, fourth = np.argpartition(-x, (0, 1, 2, 3), axis=1)[:, :4].T
    np.testing.assert_array_equal(y, q)
    rows = np.arange(len(x))
    last_two = np.maximum(p, q)
    latest = np.maximum(last_two, r)
    above = p == latest
    may_lose = (above & (wrong == r)) | ((last_two < 9) & (wrong == p))
    result = dict(gain=sign.sum()/n, eligible_fixes=(won & may_lose).sum()/n,
                  eligible_losses=(~won & may_lose).sum()/n,
                  possible_H=(won & above & (wrong == r)).sum()/n,
                  possible_L=(won & (last_two < 9) & (wrong == p)).sum()/n)

    def count(mask, t, top_three=False):
        i = rows[mask]
        result = np.zeros((len(x), 2), bool)
        if not len(i):
            return result
        panel = x[i].copy()
        new = rng.random(len(i))
        floor = ndtr(x[i, fourth[i]]) if top_three else 0.
        lower = floor+(ndtr(x[i, r[i]])-floor)*new
        high = -ndtri(ndtr(-x[i, p[i]])*new)
        downward = p[i] == t[i]
        panel[np.arange(len(i)), t[i]] = np.where(downward, ndtri(lower), high)
        padded = np.pad(panel, ((0, -len(i) % 32), (0, 0)), mode="edge")
        alt, labels = choices(ws, padded)
        target = np.where(downward, r[i], p[i])
        np.testing.assert_array_equal(labels[:len(i)], target)
        peer = alt[:, :len(i)] == target
        result[i, 0] = np.where(won[i], peer[1], peer[0])
        result[i, 1] = peer.all(0) & (wrong[i] == target)
        assert not np.any(result[:, 1] & ~may_lose)
        return result

    same_three = count(latest != q, latest, True)
    all_results = []
    for j in range(2, 10):
        possible = ((p == j) & above) | (last_two < j)
        all_results.append(count(possible, np.full(len(x), j)))
    cases = np.stack(all_results)
    uniform = cases.sum(0)/np.maximum(1, (9-last_two+above.astype(int)))[:, None]
    assert (uniform <= 1).all()
    for name, cases2 in (("latest", same_three), ("last", cases[-1]),
                         ("uniform", uniform), ("any", cases.any(0))):
        both, stuck = (sign @ cases2)/n
        result[name+"_both"] = both
        result[name+"_stuck"] = stuck
    assert result["any_stuck"] <= result["eligible_fixes"]
    return result


def witness(ws, idx, n=N):
    """Bounds allowing any one arrival and value. A grid hit certifies existence only."""
    x = np.random.default_rng([5129400+int(idx >= 1000), idx % 1000]).normal(size=(n, 10))
    (early, late), label = choices(ws, x)
    fix, lose = (early != label) & (late == label), (early == label) & (late != label)
    failed = np.where(fix, early, late)
    p, q, r = (-x).argsort(1)[:, :3].T
    np.testing.assert_array_equal(q, label)
    down = (failed == r) & (p > q) & (p > r)
    up = (failed == p) & (p < 9) & (q < 9)
    eligible = (down | up) & (fix | lose)
    success = np.zeros(n, bool)
    points = (np.arange(32)+.5)/32
    for t in range(9, 1, -1):
        valid = (down & (p == t)) | (up & (p < t) & (q < t))
        take = np.where(valid & eligible & ~success)[0]
        if not len(take):
            continue
        panel = np.repeat(x[take], len(points), axis=0)
        cut = x[take, failed[take]]
        direction = np.where(down[take], 1, -1)
        panel[:, t] = (direction[:, None]*ndtri(ndtr(direction*cut)[:, None]*points)).ravel()
        new, target = choices(ws, panel)
        np.testing.assert_array_equal(target, np.repeat(failed[take], len(points)))
        success[take] = (new == target).all(0).reshape(len(take), -1).any(1)
    a, b = (fix & success).sum(), (lose & success).sum()
    fa, fb = (fix & eligible).sum(), (lose & eligible).sum()
    assert 0 <= a <= fa and 0 <= b <= fb
    return dict(gain=(fix.sum()-lose.sum())/n, fix=a/n, loss=b/n, eligible_fix=fa/n,
                eligible_loss=fb/n, lower=(a-fb)/n, upper=(fa-b)/n, grid=(a-b)/n)


if __name__ == "__main__":
    audit.execute(sys.argv[1], evaluate, "sensitivity")
    audit.execute(sys.argv[1], witness, "witness")
