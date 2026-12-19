"""Does projecting local slopes remove bias on the fixed benchmark and on unseen copies?

Finding: research/angles/race.md
"""
import numpy as np

from az import bench
from az.estimators import race
from az.estimators import race_local as local
from az.model import NAMES, W, load, noisy
from experiments import race_check as check
from experiments.race_response import diagnose


def verify():
    w = load("example")
    d = np.geomspace(0.2, 5, 16)
    other = W(w.Wi*d, w.Wh*d[:, None]/d, w.Wo/d + 2)
    f = local.faces(8)
    p = local.predict(w, f)[0]
    assert np.all((0 <= p) & (p <= 1 + 1e-12))
    np.testing.assert_allclose(local.predict(other, f)[0], p, atol=1e-10)
    np.testing.assert_allclose(local.solve(W(*(0*a for a in w)), 8)[0], 0.1)
    z, end = np.array([-2., 2., 1., -3.]), np.array([2., -2., 4., -1.])
    h, count = local.project(z, end, 0.5)
    assert count == 2
    u = (np.arange(10000) + 0.5)/10000
    slope = ((z[:, None] + (end-z)[:, None]*u) > 0) * (end-z)[:, None]
    np.testing.assert_allclose(h, np.maximum(0, z) + np.average(slope, axis=1, weights=np.exp(-1.5*u)))
    print("Conditional derivative, bounds, change of basis and constant logits passed")


def transfer():
    ws = [w for i, name in enumerate(NAMES) for w in noisy(load(name), 0.002, 48, 127000 + i)]
    p = check.cached_truth(ws, "local", 2**21, 130000)
    print("Fresh 288, n, mean ops, RMSE, bias, ratio, pointwise 95% interval, per base ratios")
    for n in range(1, 9):
        out = check.run(ws, n, method=local)
        s = bench.score(p, out)
        print(n, f"{s['ops']:.0f} {s['rmse']:.6f} {s['bias']:+.6f} {s['mse_ratio']:.3f}",
              np.round(bench.interval(p, out), 3), np.round(list(bench.by_base(p, out).values()), 3))
    for sigma in (0, 0.001, 0.002, 0.003, 0.004, "early", "example"):
        if sigma == "example":
            ws = noisy(load("example"), 0.002, 256, 87145)
            p = check.cached_truth(ws, "example", 2**21, 91000)
        elif sigma in (0.002, 0.004, "early"):
            ws, p = check.fresh(sigma)
        else:
            ws, p = check.reference(sigma)
        ratios = [bench.score(p, check.run(ws, n, method=local))["mse_ratio"] for n in range(1, 9)]
        print("Transfer", sigma, len(ws), np.round(ratios, 3))
        if not sigma:
            print("Clean n=8", check.run(ws, 8, method=local)[:, 0])


def separate(ws, p):
    print("Context rule, projection, MSE ratios by n")
    for design, method in ((False, local), (True, race)):
        scores = []
        for n in range(1, 9):
            f = race.faces(n, local=design, local_response=method is local)
            out = [(a.mean(0) @ f.mass, ops) for w in ws for a, ops in [method.predict(w, f)]]
            scores.append(bench.score(p, np.array(out))["mse_ratio"])
        print("local" if design else "original", method.__name__, np.round(scores, 3))


if __name__ == "__main__":
    verify()
    _, ws = bench.suite(0.002, 32)
    p = bench.truth(0.002, 32)
    check.report(ws, p, 6, controls=True, method=local)
    transfer()
    diagnose(local)
    check.interventions(local)
    check.allocation(ws, p, local)
    check.timing(ws, local)
    separate(ws, p)
