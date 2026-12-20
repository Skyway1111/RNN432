"""Independent finite and geometric checks."""
import itertools as it
import numpy as np
from scipy.special import betaincinv, ndtr

from design import CAPS, METHODS, R, equal, h, learner, prefix, refine
from moments import group, label_projection


def axis(l, m):
    roles = list(it.permutations(range(l)))
    bins = list(it.permutations(range(m)))
    for c in it.product(bins, repeat=l):
        for s in it.product(roles, repeat=m):
            yield [j*l+s[j][i] for i, row in enumerate(c) for j in row]


def exhaustive(l, m, d, rng):
    q = m*l
    f = rng.normal(size=(l, q**d))
    f -= f.mean(1, keepdims=True)
    v = np.mean(f**2)
    p = np.ones((q, q))/q
    c = np.kron(np.eye(m), np.ones((l, l))/l)
    v1 = v
    for count, contrast, same in [(m-1, c-p, True), (m*(l-1), np.eye(q)-c, False)]:
        if count:
            t = p - contrast/count
            joint = t
            for _ in range(1, d):
                joint = np.kron(joint, t)
            values = f @ joint @ f.T / q**d
            v += count*values[np.eye(l, dtype=bool) == same].mean()
            for j in range(d):
                op = np.ones((1, 1))
                for k in range(d):
                    op = np.kron(op, contrast if j == k else p)
                cross = f @ op @ f.T / q**d
                v1 -= cross[np.eye(l, dtype=bool) == same].mean()
    levels = np.array(list(axis(l, m)))
    stat = []
    for axes in it.product(levels, repeat=d):
        ix = np.ravel_multi_index(axes, (q,)*d)
        stat.append(f[np.repeat(np.arange(l), m), ix].mean())
    obs = q*np.var(stat)
    np.testing.assert_allclose(obs, v, rtol=0, atol=1e-12)
    print("finite L,m,d,layouts; qV exact,observed,main only", l, m, d, len(stat), v, obs, v1)


def brute(rng):
    l, n = 5, 37
    u = rng.random((l, 2, n, 10))
    f = np.sin(u[..., 0]*7) + rng.normal(size=u.shape[:-1])
    y = (f - f.mean(-1, keepdims=True))/(n-1)
    for m in [1, 2, 3, 8]:
        _, r = group(u, f, m)
        own, fine, between = [], [], []
        for i, j in it.product(range(l), repeat=2):
            left = u[i, 0, :, None]
            right = u[j, 1, None]
            z = (y[i, 0, :, None]*y[j, 1, None, :])[..., None]
            c = np.floor(left*m) == np.floor(right*m)
            d = np.floor(left*l*m) == np.floor(right*l*m)
            if i == j:
                own.append((m-1)*(m/(m-1))**10*np.sum(z[..., 0]*(~c.any(-1))) if m > 1 else 0.)
                fine.append(np.sum(z*(m*c-1), axis=(0, 1)))
            else:
                between.append(np.sum(z*(l*m*d-m*c), axis=(0, 1)))
        np.testing.assert_allclose(r['inner'], np.mean(own), atol=1e-11)
        np.testing.assert_allclose(r['coarse'], np.mean(fine, axis=0), atol=1e-11)
        np.testing.assert_allclose(r['pair'], np.mean(between, axis=0), atol=1e-11)
    print("direct no-collision and all ten axis pair sums", l, n, "passed")


def intervals(w, x, idx):
    """Subdivide at zeros by interpolating values at endpoints, no slope jumps."""
    a, r, o = w
    i, j, k = idx
    knots = np.array([x[k], x[j], x[i], h.HIGH])
    z = np.zeros((len(knots), len(a)))
    for t, b in enumerate(x):
        z = z @ r.T + np.outer(knots if t == k else np.full(len(knots), b), a)
        left, unit = np.where(z[:-1]*z[1:] < 0)
        if len(left):
            alpha = z[left, unit]/(z[left, unit]-z[left+1, unit])
            zeros = knots[left] + alpha*(knots[left+1]-knots[left])
            values = z[left] + alpha[:, None]*(z[left+1]-z[left])
            values[np.arange(len(left)), unit] = 0.
            knots = np.r_[knots, zeros]
            order = np.argsort(knots)
            z = np.vstack((z, values))[order]
            knots = knots[order]
        z = np.maximum(z, 0.)
    score = z @ o.T
    p = np.zeros(3)
    for l, (low, high) in enumerate(zip(knots[:-1], knots[1:])):
        b = int(low >= x[j]) + int(low >= x[i])
        q = [j, k, i][b]
        s = score[l:l+2, q, None] - score[l:l+2]
        if np.any((s[0] < 0) & (s[1] < 0)) or np.any(np.all(s[:, :q] == 0, axis=0)):
            continue
        a0, a1 = 0., 1.
        for x0, x1 in s.T:
            if x0 < 0:
                a0 = max(a0, x0/(x0-x1))
            elif x1 < 0:
                a1 = min(a1, x0/(x0-x1))
        if a0 < a1:
            p[b] += ndtr(-low-a0*(high-low))-ndtr(-low-a1*(high-low))
    return p/(ndtr(-x[k])-ndtr(-h.HIGH))


def solver(rng, i):
    w = learner(i)
    g = h.lines(np.ones(8, int), rng)
    z = refine.sweep(w, g.x, g.idx, h.HIGH)
    p = np.stack([intervals(w, x, ix) for x, ix in zip(g.x, g.idx)])
    delta = abs(p-z[:, :3]).max()
    assert delta < 1e-8
    print("solver independent", i, len(p), "rows, max |delta|", delta)
    for cap in CAPS:
        for power in (1., h.POWER):
            g = h.lines(h.schedule(cap, h.GC), rng, power)
            for c in [cap, int(.73*cap)]:
                full, stop, paid, done, used, _ = prefix(w, g, 1, c)[0]
                q = h.Query(g, c)
                ref = q.run(np.concatenate([x.ravel() for x in w]))
                np.testing.assert_allclose([1-stop, paid, done*len(g.x)], ref[:3], atol=1e-11, rtol=0)
                ref = q.run(np.concatenate([x.ravel() for x in w]), unlimited=True)
                np.testing.assert_allclose([1-full, used], ref[:2], atol=1e-11, rtol=0)
    print("production values, active charges, prefix lengths exact including forced stops", i)


def grid_check(rng):
    for m in (1, 8):
        for mode in METHODS:
            g = equal(rng, m, 2, mode)
            ix = np.arange(len(g.x))
            a, b, k = g.idx.T
            assert np.all((g.x[ix, a] > g.x[ix, b]) & (g.x[ix, b] > g.x[ix, k]))
            assert np.all(np.sort(g.x, axis=1)[:, -3] == g.x[ix, k])
            np.testing.assert_allclose((ndtr(g.x[ix, a])-ndtr(g.x[ix, b]))/
                                      (h.TOP-ndtr(g.x[ix, k])), g.widths[:, 1], atol=1e-12)
            p = 1. if mode.startswith("flat") else h.POWER
            gap = (1-(1-g.widths[:, 1])**2)**(1/p)
            if mode in ("gap", "nested", "coarse", "flat"):
                assert np.all(np.sort((gap*m).astype(int).reshape(2, R, m), axis=2) == np.arange(m))
            if mode in ("gap", "nested", "global", "flat"):
                assert np.all(np.sort((gap*m*R).astype(int).reshape(2, -1)) == np.arange(R*m))
    x = rng.random(10000)
    assert abs(refine.fourth(x)-betaincinv(7, 4, x)).max() < 2e-12
    print("order, mass, beta inversion and nested gap-bin occupancy checked")


if __name__ == '__main__':
    rng = np.random.default_rng(5520040)
    for args in ((2, 2, 2), (1, 3, 3), (3, 1, 3), (2, 3, 2)):
        exhaustive(*args, rng)
    brute(rng)
    grid_check(rng)
    for i in [0, 7]:
        solver(rng, i)
