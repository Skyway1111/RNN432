"""Repeat the primary test on ARC's example alone, after freezing the estimator.

Finding: research/angles/race.md
"""
import numpy as np

from az import bench
from az.estimators import lattice
from az.model import load, noisy
from experiments.race_check import cached_truth, run


def main():
    ws = noisy(load("example"), 0.002, 256, 87145)
    p = cached_truth(ws, "example", 2**21, 91000)
    print("256 new copies of example, sigma 0.002, 2^21 inputs each")
    print(f"accuracy mean {p.mean():.6f} sd {p.std():.6f} range {p.min():.6f}-{p.max():.6f}")
    print("n     ops    RMSE      bias  MSE ratio  95% interval  secant  lattice")
    for n in range(1, 9):
        out = run(ws, n)
        s = bench.score(p, out)
        lo, hi = bench.interval(p, out, bases=1)
        secant = bench.score(p, run(ws, n, "secant"))
        lat = bench.score(p, np.array([lattice.estimate(w, s["ops"]) for w in ws]))
        print(f"{n} {s['ops']:7.0f} {s['rmse']:.6f} {s['bias']:+.6f} {s['mse_ratio']:.3f}    "
              f"[{lo:.3f},{hi:.3f}]   {secant['mse_ratio']:.3f}   {lat['mse_ratio']:.3f}", flush=True)


if __name__ == "__main__":
    main()
