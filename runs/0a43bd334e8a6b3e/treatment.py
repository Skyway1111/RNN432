"""An intervention preserving the endpoints of just one incoming activation."""

from time import process_time
import sys

import numpy as np

from az.impulse import pulse
import area, center, data
from center import TMP, I, P
from cohorts import LEVELS, read, save, weights

integrate = data.native(TMP / "edit.so", "integrate_edit", (P, P, I, P, P, P))
simulate = data.native(TMP / "edit.so", "direct_edit", (P, P, I, P, P, P, P))


def policy(w):
    a, r, o = data.as_tuple(w)
    gamma, _ = pulse((a, r, o))
    score = np.mean((gamma - 1) ** 2, axis=1)
    q = int(np.argmin(np.where(a > 0, score, np.inf)))
    assert a[q] > 0
    sites = [q]
    scales = []
    for M in (r, o - o.mean(0)):
        norm = np.linalg.norm(M, axis=0)
        cost = np.where((np.arange(16) != q) & (norm > 0), abs(norm - norm[q]), np.inf)
        s = int(cost.argmin())
        sites.append(s)
        scales.append(norm[q] / norm[s])
        np.testing.assert_allclose(norm[q], norm[s] * scales[-1], rtol=1e-13)
    return np.array(sites, "i"), np.array(scales), np.sqrt(score[q])


def conditional(w, t):
    ids, ratio, err = policy(w)
    d = np.empty((len(t), 4))
    integrate(
        w.ctypes.data,
        t.ctypes.data,
        len(t),
        ids.ctypes.data,
        ratio.ctypes.data,
        d.ctypes.data,
    )
    y = d[:, :3]
    assert np.isfinite(d).all() and y.min() >= -1e-11 and y.max() < 1.0000001
    r = np.arange(len(t))
    i, j, k = t[:, 10:13].astype(int).T
    root = d[:, 3]
    crossed = (root > t[r, k]) & (root < t[:, 17])
    nearer = abs(root - t[r, i]) < abs(root - t[r, j])
    values = np.c_[y, crossed, crossed & nearer]
    mean = (t[:, -1] @ values) / t[:, -1].sum()
    return np.r_[mean, ids, ratio, err], d


def direct(w, x, detail=False):
    ids, ratio, _ = policy(w)
    assert x.flags.c_contiguous and x.dtype == float
    d = np.empty(len(x), "i") if detail else None
    out = np.zeros(10, "i")
    simulate(
        w.ctypes.data,
        x.ctypes.data,
        len(x),
        ids.ctypes.data,
        ratio.ctypes.data,
        out.ctypes.data,
        None if d is None else d.ctypes.data,
    )
    assert out[:8].sum() == len(x) and out[9] <= out[8]
    return out, d


def numpy_check(w, x):
    # Recompute the two full trajectories from raw inputs, adding within the hidden state.
    ids, scales, _ = policy(w)
    q = ids[0]
    a, r, o = data.as_tuple(w)
    p = np.argsort(x, axis=1)
    s = p[:, -2]
    k = np.max(p[:, -3:], axis=1)
    H = 4.5
    allowed = x.max(1) <= H
    u = x[np.arange(len(x)), p[:, -4]]
    z = np.zeros((3, len(x), 16))
    norms = []
    for t in range(10):
        y = z @ r.T + x[:, t, None] * a
        z = np.maximum(y, 0)
        mask = (k == t) & allowed
        if not mask.any():
            continue
        h = y[0, mask, q]
        X = x[mask, t]
        left = np.maximum(0, h + a[q] * (u[mask] - X))
        right = np.maximum(0, h + a[q] * (H - X))
        interp = left + (right - left) * (X - u[mask]) / (H - u[mask])
        delta = interp - z[0, mask, q]
        assert delta.min() > -1e-12
        z[1, mask, q] = interp
        last = int(t == 9)
        z[2, mask, ids[1 + last]] += scales[last] * delta
        M = (o - o.mean(0)) if last else r
        A, B = np.linalg.norm((z[1:, mask] - z[0, mask]) @ M.T, axis=-1)
        norms.append(abs(A - B).max())
    scores = (z @ o.T).argmax(2)
    return np.array([1, 2, 4]) @ (scores == s), max(norms)


def pilot():
    from explore import dev

    rng = np.random.default_rng(2428000)
    x = rng.standard_normal((8192, 10))
    w = dev(2)[:, 1, 1].copy()
    dmax = 0
    for n in LEVELS:
        t, _ = center.layout(n)
        y = []
        for a in w:
            mean, rows = conditional(a, t)
            y.append(mean)
            if n == 1:
                _, test = direct(a, x, True)
                independent, d = numpy_check(a, x)
                np.testing.assert_array_equal(test, independent)
                dmax = max(dmax, d)
        wide = area.solve(w, t, 32000000, 4, False, "wide")[0]
        error = abs(wide[:, 0] - np.array(y)[:, 0])
        print("n", n, "unmodified max", error.max(), "norm error", dmax, flush=True)
        assert error.max() < 1e-9


def forecasts():
    w = weights(2)[:, :, 0]
    times = []
    for n in LEVELS:
        t, _ = center.layout(n)
        start = process_time()
        y = np.array([[conditional(a, t)[0] for a in row] for row in w])
        times.append(y)
        print("n", n, "elapsed", process_time() - start, flush=True)
    save("policy", f=np.stack(times, 2))


def verify():
    f = read("policy")["f"]
    for k, n in enumerate(LEVELS):
        ref = read(f"f2_{n}")["pred"][:, :, 0, 14]
        np.testing.assert_allclose(f[:, :, k, 0], ref, rtol=0, atol=1e-9)
    print("unmodified interval solver check passed")


def measure():
    w = weights(2)[:, :, 0]
    out = np.empty((*w.shape[:2], 2, 10), "i")
    start = process_time()
    for b, row in enumerate(w):
        for arm, a in enumerate(row):
            for h in (0, 1):
                rng = np.random.default_rng([2437000, b, arm, h])
                x = rng.standard_normal((2**17, 10))
                out[b, arm, h], _ = direct(a, x)
        if (b + 1) % 24 == 0:
            print("direct edits", b + 1, "cpu", process_time() - start, flush=True)
    save("effects", counts=out)


if __name__ == "__main__":
    for a in sys.argv[1:]:
        dict(quick=pilot, forecast=forecasts, check=verify, truth=measure)[a]()
