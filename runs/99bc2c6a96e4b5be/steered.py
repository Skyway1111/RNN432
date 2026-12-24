"""Paired effect of moving unseen twins two natural standard deviations each way."""
import sys
from pathlib import Path

import numpy as np

from read import late

g = np.random.default_rng(5745000)
for j in (59, 98, 108):
    Z = [np.load(Path(sys.argv[1]) / f"steer-{j}-{k}.npz") for k in range(48)]
    A = np.stack([z["acc"] for z in Z])
    L = np.stack([late(a) for a in A])
    rows = {"toward the light": L[:, 1] - L[:, 0], "away from it": L[:, 2] - L[:, 0], "random, one way": L[:, 3] - L[:, 0], "random, other way": L[:, 4] - L[:, 0],
            "light, toward minus away": (L[:, 1] - L[:, 2]) / 2, "random, one minus other": (L[:, 3] - L[:, 4]) / 2}
    rows["light minus random, signed"] = rows["light, toward minus away"] - rows["random, one minus other"]
    print(f"# Start {5724000 + j}: untouched {L[:, 0].mean():.3f}, nudge {np.mean([z['size'] for z in Z]) * 2:.3f} of the weight length")
    k = g.integers(0, 48, (10000, 48))
    for n, v in rows.items():
        lo, hi = np.percentile(v[k].mean(1), [2.5, 97.5])
        print(f"  {n:26s} {v.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]  same sign in {max((v > 0).mean(), (v < 0).mean()):.2f}")
    print("  accuracy straight after (2,560): untouched, toward, away, random x2", A[:, :, 0].mean(0).round(3))
