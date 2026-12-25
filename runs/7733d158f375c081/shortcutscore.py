"""Effect of early data on later wealth, paired by start."""
import sys

import numpy as np

z = np.load(sys.argv[1])
c, arms = z["curves"], list(z["arms"])
L = c[:, :, 23:32].mean(2)
K = np.random.default_rng(5781000).integers(0, L.shape[1], (4000, L.shape[1]))
print(f"{'early data':14s} wealth   spread  poorest tenth  richest tenth   change against ordinary          mean accuracy at 1024, 2048, 4096, 8192, 16384")
for a, n in enumerate(arms):
    d = L[a] - L[0]
    m = d[K].mean(1)
    print(f"{n:14s} {L[a].mean():.3f}   {L[a].std():.3f}   {np.quantile(L[a], 0.1):.3f}          {np.quantile(L[a], 0.9):.3f}         {d.mean():+.4f} [{np.percentile(m, 2.5):+.4f}, {np.percentile(m, 97.5):+.4f}]   ", c[a][:, [1, 3, 7, 15, 31]].mean(0).round(3), "" if not a else f"same fate as ordinary r={np.corrcoef(L[a], L[0])[0, 1]:.2f}")
