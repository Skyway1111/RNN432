"""Score the 128 fresh initializations. Resample whole starts."""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

CAP = 24064
Z = [np.load(Path(sys.argv[1]) / f"fresh-{j}.npz") for j in range(128)]
T = np.stack([z["clock"] for z in Z]).astype(float)
A = np.stack([z["acc"] for z in Z])
g = np.random.default_rng(5727000)
K = g.integers(0, 128, (10000, 128))


def line(name, f):
    lo, hi = np.percentile([f(k) for k in K], [2.5, 97.5])
    print(f"{name:52s} {f(np.arange(128)):.3f} [{lo:.3f}, {hi:.3f}]")


for a, t in enumerate(Z[0]["ages"]):
    x, y = T[:, a].T
    d, ok = abs(x - y), (x < CAP) & (y < CAP)
    m, q = (x + y) / 2, A[:, a]
    line(f"step {t}: correlation of finish times", lambda k: np.corrcoef(x[k], y[k])[0, 1])
    print(f"    rank correlation {spearmanr(x, y)[0]:.3f}, both finished n={ok.sum()} r={np.corrcoef(x[ok], y[ok])[0, 1]:.3f}, misses {(T[:, a] == CAP).mean():.3f}")
    print(f"    median gap {np.median(d):.0f}, mean gap {d.mean():.0f}, median finish {np.median(T[:, a]):.0f}, sd {T[:, a].std():.0f}")
    line(f"    accuracy {q.mean():.3f}, squared correlation with finish", lambda k: np.corrcoef(q[k], m[k])[0, 1] ** 2)
line("gain in correlation, 512 to 2048", lambda k: np.corrcoef(*T[k, 2].T)[0, 1] - np.corrcoef(*T[k, 1].T)[0, 1])
line("gain in correlation, 0 to 2048", lambda k: np.corrcoef(*T[k, 2].T)[0, 1] - np.corrcoef(*T[k, 0].T)[0, 1])
f = T[:, 2, 0]
lo, hi = f <= np.quantile(f, .25), f >= np.quantile(f, .75)
print("sort at 2048 by one future, median finish of the other: fastest quarter", np.median(T[lo, 2, 1]), "slowest quarter", np.median(T[hi, 2, 1]), "their accuracy at 2048", A[lo, 2].mean().round(3), A[hi, 2].mean().round(3))
print("CPU seconds", sum(float(z["cpu"]) for z in Z).__round__())
