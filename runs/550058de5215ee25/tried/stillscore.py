"""usage: stillscore.py DIR   What later accuracy, and what share of networks' advantages, needs each group of weights to keep changing after 4,096?"""
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    F = np.stack([np.load(p)["acc"][:, -9:].mean(1) for p in sorted(Path(sys.argv[1]).glob("still-4096-*.npz"))])
    k = np.random.default_rng(5829003).integers(0, len(F), (4000, len(F)))
    print(len(F), "starts, held still from 4,096")
    for j, n in enumerate(("nothing", "16 input weights", "16 random others", "160 readout weights", "256 recurrent weights")):
        d = F[:, j] - F[:, 0]
        w = lambda i: 1 - np.cov(F[i, j], F[i, 0])[0, 1] / F[i, 0].var(ddof=1)
        q = np.quantile([w(i) for i in k], [0.025, 0.975])
        e = np.quantile(d[k].mean(1), [0.025, 0.975])
        print(f"  {n:22s} mean {F[:, j].mean():.3f}  change {d.mean():+.4f} [{e[0]:+.4f}, {e[1]:+.4f}]  sd {F[:, j].std(ddof=1):.4f}  r with intact {np.corrcoef(F[:, j], F[:, 0])[0, 1]:+.2f}  share of advantages lost {w(np.arange(len(F))):.2f} [{q[0]:.2f}, {q[1]:.2f}]")
