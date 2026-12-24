"""Share of fate that survives when only one aspect of a start is kept."""
import sys

import numpy as np

z = np.load(sys.argv[1])
fate = lambda c: c[..., 23:32].mean(-1)
B, L, names = fate(z["base"]), fate(z["curves"]), list(z["names"])
n = B.shape[1]
K = np.random.default_rng(5751000).integers(0, n, (4000, n))


def share(k):
    b, l = B[:, k], L[:, k]
    m = b.mean(0) - b.mean()
    v = (b.var(1).sum() + l[0].var()) / 3
    return np.array([((l[a] - l[a].mean()) * m).mean() / v for a in range(len(l))])


e, D = share(np.arange(n)), np.array([share(k) for k in K])
print(f"{n} starts. Later accuracy {B.mean():.3f}, sd {B.std():.4f}. Two base streams agree r = {np.corrcoef(B)[0, 1]:.3f}")
print(f"{'kept':26s} share of fate, 95% range      of what a full copy keeps   mean accuracy")
for a, s in enumerate(names):
    lo, hi = np.percentile(D[:, a], [2.5, 97.5])
    print(f"{s:26s} {e[a]:+.3f} [{lo:+.3f}, {hi:+.3f}]   {e[a] / e[0]:+.2f} [{np.percentile(D[:, a] / D[:, 0], 2.5):+.2f}, {np.percentile(D[:, a] / D[:, 0], 97.5):+.2f}]   {L[a].mean():.3f}")
