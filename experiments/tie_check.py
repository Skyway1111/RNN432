"""Does the tie projection transfer to fresh weights, and which deductions earn their cost?

Finding: research/angles/tie.md
"""

import numpy as np
import torch as th
from scipy.special import ndtr, ndtri, roots_legendre

from az import bench
from az.estimators import tie
from az.estimators.sline import sline
from az.model import DATA, NAMES, SAMPLE_OPS, accuracy, correct, load, noisy


def fresh(sigma):
    if not sigma:
        return [load(name) for name in NAMES]
    return [w for i, name in enumerate(NAMES) for w in noisy(load(name), sigma, 8, 18000 + i)]


def reference(sigma):
    ws = fresh(sigma)
    path = DATA / "cache" / f"tie_{sigma}.npy"
    if path.exists():
        return ws, np.load(path)
    path.parent.mkdir(exist_ok=True)
    p = np.concatenate(
        [accuracy(ws[i : i + 8], 2 ** (24 if sigma else 26), seed=31000 + i, chunk=2**18) for i in range(0, len(ws), 8)]
    )
    np.save(path, p)
    return ws, p


def check():
    """Check moment identities and compare knot integration with the affine-coefficient implementation."""
    for name in NAMES:
        w = load(name)
        *_, mass, frame = tie.rule(4)
        g = tie.sensitivities(w)
        z = tie.project(g, mass, frame)
        dot = (z * g.reshape(720, 1, 7)).sum(2)
        np.testing.assert_allclose((mass[..., None] * z).sum(1), 0, atol=1e-12)
        np.testing.assert_allclose((mass * dot**2).sum(1), (g**2).sum(2).ravel(), atol=1e-10)
        *data, _ = tie.lines(w, 4)
        exact, _ = sline(*(th.as_tensor(a, device=tie.DEV) for a in (*w, *data)))
        new, _ = tie.integrate(w, *data)
        np.testing.assert_allclose(new, exact.cpu().numpy(), atol=1e-8, rtol=0)
    print("Moment checks and 69,120 line integrals passed")


def gauss(w, n):
    """Same projection, replace breakpoint integration with five-point Gauss-Legendre in conditional CDF."""
    x, q, t, m, wt = tie.lines(w, n)
    v, b = roots_legendre(5)
    xs = np.broadcast_to(x, (5, *x.shape)).copy()
    xs[:, np.arange(len(x)), q] = ndtri(ndtr(t) + (1 + v[:, None]) / 2 * (ndtr(m) - ndtr(t)))
    hits = correct([w], th.as_tensor(xs.reshape(1, -1, 10), device=tie.DEV))
    cost = tie.SETUP + len(x) * (tie.RULE + tie.PROJECT + 5 * (SAMPLE_OPS + 12))
    return (b / 2) @ hits.cpu().numpy().reshape(5, -1) @ wt, cost


def report(name, p, out):
    s = bench.score(p, out)
    ratios = bench.by_base(p, out).values()
    print(
        f"{name:16} {s['ops']:.3e} {s['rmse']:.6f} {s['bias']:+.6f} {s['mse_ratio']:.3f}  ",
        " ".join(f"{r:6.2f}" for r in ratios),
        flush=True,
    )


if __name__ == "__main__":
    check()
    for sigma in (0, 0.002, 0.001, 0.003):
        ws, p = reference(sigma)
        print(f"sigma={sigma} models={len(ws)} truth mean={p.mean():.7f}")
        print("method n         ops       rmse     bias      ratio    example   s0     s1     s2     s3     s4")
        if not sigma:
            print("reference", p)
        grids = (4, 6, 8, 12) if sigma else (3, 4, 5, 6, 7, 8, 10, 12, 16)
        for n in grids:
            out = np.array([tie.solve(w, n) for w in ws])
            report(f"tie {n}", p, out)
            if not sigma:
                print("estimates", out[:, 0])
            if sigma == 0.002:
                report(f"no gradient {n}", p, np.array([tie.solve(w, n, orient=False) for w in ws]))
                report(f"Gauss {n}", p, np.array([gauss(w, n) for w in ws]))
