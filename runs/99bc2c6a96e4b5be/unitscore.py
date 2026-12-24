"""Share of the gap between sides that follows the exchanged part, pooled over both directions."""
import sys
from pathlib import Path

import numpy as np

from read import late

g = np.random.default_rng(5747000)
for j, (i, c) in {59: (9, 12), 98: (2, 11)}.items():
    L = np.stack([late(np.load(Path(sys.argv[1]) / f"unit-{j}-{k}.npz")["acc"]) for k in range(48)])
    gap = L[:, 0] - L[:, 1]
    K = g.integers(0, 48, (10000, 48))
    q = lambda f: np.percentile([f(k) for k in K], [2.5, 97.5])
    print(f"# Start {5724000 + j}: later accuracy {L[:, 0].mean():.3f} with unit {i} positive, {L[:, 1].mean():.3f} otherwise, gap {gap.mean():.4f} [{q(lambda k: gap[k].mean())[0]:.4f}, {q(lambda k: gap[k].mean())[1]:.4f}]")
    for a, n in ((2, f"whole unit {i}"), (4, f"input weight of {i} only"), (6, f"control unit {c}")):
        moved = ((L[:, 0] - L[:, a]) + (L[:, a + 1] - L[:, 1])) / 2
        harm = (L[:, a] + L[:, a + 1] - L[:, 0] - L[:, 1]) / 2
        f = lambda k: moved[k].mean() / gap[k].mean()
        print(f"  {n:26s} share {f(np.arange(48)):+.3f} [{q(f)[0]:+.3f}, {q(f)[1]:+.3f}]  accuracy change from mixing {harm.mean():+.4f}  up host {L[:, a].mean():.3f} down host {L[:, a + 1].mean():.3f}")
