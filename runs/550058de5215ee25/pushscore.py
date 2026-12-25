"""usage: pushscore.py DIR   Does moving the forward reading at 4,096 move later accuracy, and does the move last?"""
import sys
from pathlib import Path

import numpy as np

from forward import lift


def score(d):  # returns up minus down in later accuracy with its interval, then in the reading at 4,096, 6,144 and 8,192
    Z = [np.load(p) for p in sorted(Path(d).glob("push-*.npz"))]
    F = np.stack([z["acc"][:, -9:].mean(1) for z in Z])
    L = [np.stack([lift(z[k])[:, 0] for z in Z]) for k in ("W0", "W1", "W2")]
    k = np.random.default_rng(5839300).integers(0, len(F), (4000, len(F)))
    out = {}
    print(len(F), "starts pushed at 4,096. up minus down, 95% over starts")
    for n, a, b in (("earlier inputs on later positions", 1, 2), ("later inputs on earlier positions", 3, 4), ("random change, same length", 5, 6)):
        e = F[:, a] - F[:, b]
        q = np.quantile(e[k].mean(1), [0.025, 0.975])
        m = [(v[:, a] - v[:, b]).mean() for v in L]
        out[n] = (e.mean(), *q, *m)
        print(f"  {n:36s} later accuracy {e.mean():+.4f} [{q[0]:+.4f}, {q[1]:+.4f}]   forward reading at 4,096 {m[0]:+.4f}, 6,144 {m[1]:+.4f}, 8,192 {m[2]:+.4f}   r of fate with intact {np.corrcoef(F[:, a], F[:, 0])[0, 1]:.2f}")
    return out


if __name__ == "__main__":
    score(sys.argv[1])
