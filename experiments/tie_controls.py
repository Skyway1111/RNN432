"""Does projection need the target network's sensitivities, and does it beat the family lattice?

Finding: research/angles/tie.md
"""

import numpy as np

from az import bench
from az.estimators import lattice, tie
from az.model import load

MATCH = (3, 4, 5, 6, 7, 8, 10, 12, 16, 20, 24)
SWAP = (3, 5, 7, 8)


def report(n, method, p, out):
    stats = bench.score(p, out)
    print(f"{n:2} {method:9} {stats['ops']:.4e} {stats['bias']:+.6f} {stats['mse_ratio']:.4f}", flush=True)


if __name__ == "__main__":
    _, ws = bench.suite(0.002, 32)
    p = bench.truth(0.002, 32)
    example = load("example")
    print(" n method    mean ops   bias      mse/samp")
    for n in (*range(2, 21), 24):
        out = np.array([tie.solve(w, n) for w in ws])
        report(n, "tie", p, out)
        if n in MATCH:
            budget = out[:, 1].mean()
            report(n, "lattice", p, np.array([lattice.estimate(w, budget) for w in ws]))
        if n in SWAP:
            report(n, "fixed g", p, np.array([tie.solve(w, n, reference=example) for w in ws]))
