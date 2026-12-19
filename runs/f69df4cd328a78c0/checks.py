"""Cheap excluded tests before any fresh run."""
from fractions import Fraction
import resource
import time

import numpy as np
import torch
from scipy.special import ndtr, ndtri

from az.model import W, load, logits, noisy
import estimate
from forecast import forecast, ranks
from measure import analyze, forward


def witness():
    """Exact binary-rational replay and first-switch certificate on the development witness."""
    x0 = np.random.default_rng([318221, 0]).standard_normal((3105, 10))[-1:]
    original = noisy(load("example"), .002, 1, 8177948)[0]
    f = forecast(original, x0, *ranks(x0))
    assert f["warn"][0] and f["site"][0, 0] == 7*16 and f["h"][0] == 5
    rational = np.vectorize(Fraction, otypes=[object])
    wi, wh, wo = map(rational, original)
    x = rational(x0[0])
    r, q, p = x.argsort()[-3:]
    d = Fraction(3, 4)*min(x[p]-x[q], x[q]-x[r])
    assert (r, q, p) == (5, 6, 9)
    # Intercept at the center and directional derivative on the center cell.
    h = v = np.zeros(16, dtype=object)
    z, g = [], []
    for t, u in enumerate(x):
        z.append(wh @ h + wi*u)
        g.append(wh @ v + wi*int(t == q))
        h, v = np.maximum(z[-1], 0), g[-1]*(z[-1] > 0)
    knots = sorted((abs(a/b), t, j) for t, (u, s) in enumerate(zip(z, g))
                   for j, (a, b) in enumerate(zip(u, s)) if b)
    radius, t, j = knots[0]
    assert radius < d < knots[1][0] and (t, j) == (7, 0)
    bend = -z[t][j]/g[t][j]
    dose = (d*abs(g[t][j])-abs(z[t][j]))/2
    back = wo[q]-wo[r]
    for step in range(9, t, -1):
        back = (back*(z[step] > 0)) @ wh
    jhat = dose*back[j]
    slope = (wo[q]-wo[r]) @ v
    left = -d*slope + 2*jhat*(bend < 0)
    right = d*slope + 2*jhat*(bend > 0)
    folded = abs((wo[q]-wo[r]) @ h)
    assert min(left, right) > folded
    np.testing.assert_allclose([f["j"][0], f["dose"][0, 0], f["lift"][0]],
                               list(map(float, (jhat, dose, min(left, right)))), atol=1e-10)
    print("DEVELOPMENT ONLY f0f2677 example noise 8177948 .002 row [318221,0] 3104", x0[0].tolist())
    print("Before reading outputs, rational h=5 first root t7 unit0 x6", float(x[q]+bend),
          "predicted hidden dose,J,left lift,right lift,folded",
          list(map(float, (dose, jhat, left, right, folded))))
    points = np.stack([x]*4)
    points[:, q] += [-d, bend, Fraction(0), d]
    hidden = np.zeros((4, 16), dtype=object)
    for step, u in enumerate(points.T):
        a = hidden @ wh.T + u[:, None]*wi
        for k in range(16):
            if (step, k) != (t, j):
                assert (a[:, k] > 0).all() or (a[:, k] < 0).all()
            else:
                assert a[1, k] == 0 and a[0, k]*a[-1, k] < 0
        hidden = np.maximum(a, 0)
        if step == t:
            patch = hidden[2]+np.eye(16, dtype=int)*dose
        elif step > t:
            patch = np.maximum(patch @ wh.T+x[step]*wi, 0)
    y = hidden @ wo.T
    edited = patch @ wo.T
    m = y[:, q]-y[:, r]
    assert list(y.argmax(1)) == [q, r, r, q]
    assert m[0]-m[2] == left and m[-1]-m[2] == right
    assert edited[j, q]-edited[j, r] == m[2]+jhat and edited[j].argmax() == q
    # Strict signs at all segment boundaries certify no extra switch, by induction in time.
    assert all(min(row[q], row[r]) > max(np.delete(row, [q, r])) for row in y)
    print("Rational sole switch PASS. q-r left,knot,center,right margins", list(map(float, m)),
          "edit margin", float(m[2]+jhat), "other positive equal-dose repairs",
          int((edited.argmax(1) == q).sum())-1, "/15")


def intervals():
    # Two branches, center dip, unique old rival. Endpoints both recover iff 6/7 < x < 8/7.
    y = np.full((3, 1, 10), -5.)
    y[:, 0, 0] = [1., -1., 1.]
    y[:, 0, 1] = 0
    t, b, m, p, q = map(np.array, ([0.], [1.], [2.], [2], [0]))
    pr, _ = estimate.integrate(y, t, b, m, p, q)
    np.testing.assert_allclose(pr, (ndtr(8/7)-ndtr(6/7))/(ndtr(2)-.5), atol=1e-14)
    y[:, 0, [1, 3]] = y[:, 0, [3, 1]]
    assert estimate.integrate(y, t, b, m, p, q)[0][0] == 0
    rng = np.random.default_rng(20217)
    count = 64
    y = rng.standard_normal((3, count, 10))
    y[:, :, 0] += np.array([4., -2., 4.])[:, None]
    t, b, m = np.sort(rng.standard_normal((3, count)), 0)
    p = rng.integers(2, 10, count)
    prob = estimate.integrate(y, t, b, m, p, np.zeros(count, int))[0]
    largest = 0
    for i in range(count):
        n = 16384
        v = ndtri(ndtr(t[i])+(np.arange(n)+.5)/n*(ndtr(m[i])-ndtr(t[i])))
        d = .75*np.minimum(v-t[i], m[i]-v)
        def winner(s):
            return np.stack([np.interp(s, [t[i], b[i], m[i]], a) for a in y[:, i].T]).argmax(0)
        k = winner(v)
        hits = (k != 0) & (k < p[i]) & (winner(v-d) == 0) & (winner(v+d) == 0)
        largest = max(largest, abs(prob[i]-hits.mean()))
    assert largest < 5/n
    print("PASS old vs late rival, integrated analytic 6/7..8/7 and", count,
          "random affine dips vs 16384 CDF nodes, max absolute discrepancy", largest)


def gauge(w, x, seed):
    rng = np.random.default_rng(seed)
    a = 2.**rng.integers(-3, 4, 16)
    s = rng.permutation(16)
    w2 = W(w.Wi[s]*a, w.Wh[s][:, s]*a[:, None]/a, (w.Wo[:, s]/a + rng.normal(size=16))*2)
    p, q, r = ranks(x)
    mask = (q < p) & (p >= 2)
    inputs = tuple(z[mask] for z in (x, p, q, r))
    f, g = (forecast(v, *inputs) for v in (w, w2))
    for key in ("warn", "free", "on", "h"):
        np.testing.assert_array_equal(f[key], g[key])
    for key in ("j", "lift", "folded", "peak"):
        np.testing.assert_allclose(2*f[key], g[key], atol=1e-8)
    on = f["on"]
    t, j = divmod(g["site"][on, 0], 16)
    np.testing.assert_array_equal(f["site"][on, 0], t*16+s[j])
    np.testing.assert_allclose(f["dose"][on, 0]*a[j], g["dose"][on, 0], atol=1e-10)
    k, l = [estimate.project(v, *inputs, "gate")[0] for v in (w, w2)]
    np.testing.assert_allclose(k, l, atol=1e-8)


def smoke():
    witness()
    intervals()
    x = np.random.default_rng([318221, 0]).standard_normal((65536, 10))
    w = noisy(load("s1"), .004, 1, 900733)[0]
    gauge(w, x[:4096], 7457)
    y = logits([w], torch.tensor(x[None, :4096]))[0].numpy()
    np.testing.assert_allclose(y, forward(w, x[:4096]), atol=1e-9)
    start = time.process_time()
    a = analyze(w, x)
    elapsed = time.process_time()-start
    assert np.isfinite(a["outcome"]).all()
    sample = estimate.methods(w, 120015, root=318211)
    np.testing.assert_allclose(sample["var"][-1], 0, atol=1e-20)
    print("PASS excluded s1 .004 900733, center vs Torch, permutation, rescaling, readout shift, "
          "full Gaussian block, estimator costs. CPU_s/block", elapsed)
    print("Preflight CPU_s peak_KiB", time.process_time(), resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    smoke()
