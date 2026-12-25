"""usage: forbidscore.py DIR   Mean and spread of later accuracy when no always-on unit may start to switch from some age on."""
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    Z = [np.load(p) for p in sorted(Path(sys.argv[1]).glob("forbid-*.npz"))]
    A = np.stack([z["acc"] for z in Z])  # start, arm (1,024, 2,048, 4,096, 8,192, intact), checks every 512 updates
    F, k = A[:, :, -9:].mean(2), np.random.default_rng(5829001).integers(0, len(Z), (4000, len(Z)))
    print(len(Z), "starts. mean over 12,288-16,384")
    for j, name in enumerate(("from 1,024", "from 2,048", "from 4,096", "from 8,192", "never")):
        b = F[k]
        r = F[:, j].var() / F[:, 4].var()
        ri = np.quantile(b[..., j].var(1) / b[..., 4].var(1), [0.025, 0.975])
        c = np.quantile([np.corrcoef(F[i, j], F[i, 4])[0, 1] for i in k[:1000]], [0.025, 0.975])
        w = lambda i: 1 - np.cov(F[i, j], F[i, 4])[0, 1] / F[i, 4].var(ddof=1)
        q = np.quantile([w(i) for i in k[:2000]], [0.025, 0.975])
        print(f"  share of advantages that is lost {w(np.arange(len(F))):.2f} [{q[0]:.2f}, {q[1]:.2f}]", end="")
        print(f"  forbidden {name:11s} mean {F[:, j].mean():.3f}  sd {F[:, j].std(ddof=1):.4f}  variance over intact {r:.2f} [{ri[0]:.2f}, {ri[1]:.2f}]   correlation with intact {np.corrcoef(F[:, j], F[:, 4])[0, 1]:+.2f} [{c[0]:+.2f}, {c[1]:+.2f}]   at 16,384 {A[:, j, -1].mean():.3f}")
