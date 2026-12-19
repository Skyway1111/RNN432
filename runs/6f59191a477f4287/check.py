"""Independent endpoint subdivision and cost audit. No derivative-jump recursion."""
from math import comb
import numpy as np
from scipy.special import betaincinv, ndtr, ndtri, stdtr

from az import field, panel
from az.estimators import refine
from experiments import conditional_integral as ci
from stats import rng


def oracle(w, x, idx, high, angular=False):
    """Track piece endpoints. Count sparsity independently for generic dense weights."""
    i, j, k = map(int, idx)
    a, r, o = w
    h = np.maximum(x[0] * a, 0)
    active_cost = dense_cost = 17
    multiplies = 0
    for t in range(1, k):
        h = np.maximum(r @ h + x[t] * a, 0)
        active_cost += 32 + 16 * np.count_nonzero(h)
        dense_cost += 16 + 256
        multiplies += 1
    knots = np.array([x[k], high])
    z = r @ h + knots[:, None] * a
    active_cost += 16 * (10 - k)
    dense_cost += 16 * (10 - k)
    live = np.zeros(2, bool)
    for t in range(k, 10):
        M = o if t == 9 else r
        d = len(M)
        # Locate all interior zeroes by linear interpolation of actual endpoint values.
        piece, unit = np.nonzero((z[1:] * z[:-1]) < 0)
        f = z[piece, unit] / (z[piece, unit] - z[piece + 1, unit])
        root = knots[piece] + np.diff(knots)[piece] * f
        inv = sum(np.count_nonzero(f[h+1:][piece[h+1:] == p] < f[h]) for h, p in enumerate(piece))
        cnt = np.count_nonzero(z > 0, axis=1)
        m = len(knots) - 2
        common = 33*(m+1) + (4 + d)*len(f) + inv + 16*m
        dense_cost += common + (2 + m)*d*16
        active_cost += common + 16*(1 + m) + d*(2*cnt[0] + cnt[1:-1] @ live[1:-1])
        multiplies += m + 1
        old = np.vstack([z, z[piece] + (z[piece+1] - z[piece])*f[:, None]])
        old[len(knots) + np.arange(len(f)), unit] = 0.
        all_knots = np.r_[knots, root]
        order = np.argsort(all_knots)
        knots = all_knots[order]
        live = np.r_[live & (cnt > 0), np.ones(len(f), bool)][order]
        z = np.maximum(old[order], 0) @ M.T
        if t < 9:
            z += x[t + 1]*a

    # Merge the two task-label changes into the knot list. Intersect nine half-lines
    # in normalized local coordinates. CDF calls use scipy rather than the sweep.
    cuts = np.sort(np.r_[knots, x[j], x[i]])
    scores = np.column_stack([np.interp(cuts, knots, col) for col in z.T])
    band = (cuts[:-1] >= x[j]).astype(int) + (cuts[:-1] >= x[i])
    target = np.array([j, k, i])[band]
    q = np.arange(len(target))
    left = scores[q, target, None] - scores[:-1]
    right = scores[q+1, target, None] - scores[1:]
    strict = np.arange(10) < target[:, None]
    lose0 = (left < 0) | ((left == 0) & strict)
    lose1 = (right < 0) | ((right == 0) & strict)
    dead = (lose0 & lose1).any(1)
    cross = np.divide(left, left-right, out=np.zeros_like(left), where=left != right)
    lo = np.where(lose0, cross, 0).max(1)
    hi = np.where(lose1, cross, 1).min(1)
    good = (~dead) & (hi > lo)
    start = cuts[:-1] + np.diff(cuts)*lo
    end = cuts[1:] - np.diff(cuts)*(1-hi)
    connected = good[1:] & good[:-1] & (band[1:] == band[:-1]) & (lo[1:] == 0) & (hi[:-1] == 1)
    arcs = good.sum() - connected.sum()
    tail = (lambda t: stdtr(9, -3*t)) if angular else (lambda t: ndtr(-t))
    mass = np.bincount(band[good], weights=tail(start[good]) - tail(end[good]), minlength=3)
    mass = mass / (tail(x[k]) - tail(high))
    n = len(knots) - 2
    common = (30 + 27*len(q) + 6*((lose0 | lose1)[~dead]).sum() + 10*n
              + (45 if angular else 25)*(1+arcs) + 1)
    return np.r_[mass, active_cost+common, dense_cost+common, n, len(q), arcs, multiplies]


def law():
    # Compare every generated coordinate on fresh layouts to direct order statistics.
    largest = np.zeros(4)
    for n in (1, 4, 16, 64):
        key = 5190001, n
        gen = rng(*key)
        u = ci.design(n, "joint", gen).T
        count = len(u)
        roles = np.repeat(ci.ROLES, n, axis=0)
        order = gen.permutation(count)
        x, idx, q = ci.histories(n, "joint", rng(*key))
        assert np.array_equal(idx, roles[order])
        u = u[order]
        c = ndtr(x)/ci.TOP
        row = np.arange(count)
        a, b, k = idx.T
        f = betaincinv(7, 4, u[:, 0])
        low = np.sort(c, axis=1)[:, 5::-1]
        lower_u = (low/np.c_[f, low[:, :-1]])**np.arange(6, 0, -1)
        rel = np.c_[c[row, k], c[row, b], c[row, a], np.ones(count)]
        residuals = (c[row, k]-f, lower_u-u[:, 3:9],
                     q-np.diff(rel, axis=1)/(1-f[:, None]),
                     (1-q[:, 1])**2-(1-u[:, 1]))
        largest = np.maximum(largest, [np.max(np.abs(v)) for v in residuals])
        np.testing.assert_allclose(q[:, 0], u[:, 2]*(1-q[:, 1]), atol=1e-12)
        np.testing.assert_allclose(np.sort(c, axis=1)[:, -4], f, atol=1e-13)
        free = np.nonzero(~(np.arange(10)[None, :, None] == idx[:, None, :]).any(2))[1].reshape(-1, 7)
        # Recover the mixed-radix rank independently by following sorted free slots.
        perm = np.take_along_axis(free, np.argsort(-c[row[:, None], free]), axis=1)
        code = np.zeros(count, dtype=int)
        for j in range(6):
            pos = (free == perm[:, j:j+1]).argmax(1)
            code = (7-j)*code + pos-j
            free[row, pos] = free[:, j]
            free[:, j] = perm[:, j]
        np.testing.assert_array_equal(code, np.floor(u[:, 9]*5040).astype(int))
        np.testing.assert_array_equal(np.sort((u*count).astype(int), axis=0),
                                      np.broadcast_to(np.arange(count)[:, None], u.shape))
        by_role = u[np.argsort(order)].reshape(240, n, 10)
        np.testing.assert_array_equal(np.sort((by_role*n).astype(int), axis=1),
                                      np.broadcast_to(np.arange(n)[None, :, None], by_role.shape))
    print("Rank-law max errors f, lower spacings, label probabilities, gap transform", largest)
    assert largest.max() < 1e-10
    print("Verified mixed-radix permutations and global and within-placement Latin bins")
    print("Gaussian omitted ten-input probability", 1-ndtr(5.5)**10,
          "angular max omitted conditional", stdtr(9, -15)/stdtr(9, -np.sqrt(3)))
    assert len(ci.ROLES) == 2*comb(10, 3)


def verify():
    law()
    starts = panel.terminals()
    errors = []
    for l, b in enumerate([0, 3, 7, 13, 20, 31]):
        w = field.unpack(starts[b] + [.002, .004][l%2]*rng(5190002, b).standard_normal(432), 16, 10)
        x, idx, _ = ci.histories(1, "joint", rng(5190003, b), top=1.)
        for angular in (False, True):
            hi = 5. if angular else 5.5
            mask = (np.arange(10)[None, :] != idx[:, 2:])
            z = x/np.linalg.norm(x*mask, axis=1)[:, None] if angular else x
            out = refine.sweep(w, z, idx, hi, angular=angular)
            test = np.array([oracle(w, row, ijk, hi, angular) for row, ijk in zip(z, idx)])
            errors.append(np.abs(test[:, :8] - out))
            # Exhausting a cap midway through the next row must return only full rows.
            cap = int(out[:117, 3].sum())
            for delta, done in [(-1, 116), (0, 117), (1, 117)]:
                clipped = refine.sweep(w, z, idx, hi, cap + delta, angular=angular)
                np.testing.assert_array_equal(clipped[:done], out[:done])
                assert not clipped[done:].any()
    err = np.stack(errors).reshape(-1, 2, len(x), 8)
    print("Independent endpoint solver per law", err.size//16, "lines")
    print("Max disagreement band 1..3, active, dense, gate roots, pieces, arcs")
    print(err.max((0, 2)))
    print("Cap checks 36 passed")
    assert err[..., :3].max() < 1e-8
    assert not err[..., 3:].any()
    tied = np.zeros(432)
    x, idx, q = ci.histories(1, "joint", rng(5190004))
    expect = q*(idx[:, [1, 2, 0]] == 0)
    out = refine.sweep(field.unpack(tied, 16, 10), x, idx, 5.5)
    np.testing.assert_allclose(out[:, :3], expect, atol=1e-13, rtol=0)
    print("All-zero model: first-index ties match analytic band weights on all 240 roles")


if __name__ == "__main__":
    verify()
