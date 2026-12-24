"""How small a change at birth is enough to lose the fate, does its place matter, and does it grow?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from birth import N, draw
from fast import pack, race

if __name__ == "__main__":
    z = np.load(sys.argv[1])
    W, g = z["W"], np.random.default_rng(5752000)
    off = np.setdiff1d(np.arange(16, 272), 16 + 17 * np.arange(16))
    pools = {"16 input weights": (np.arange(16), 16), "16 recurrent weights": (off, 16), "16 output weights": (np.arange(272, 432), 16),
             "16 weights anywhere": (np.arange(432), 16), "4 weights anywhere": (np.arange(432), 4), "1 weight anywhere": (np.arange(432), 1)}
    A = {"nothing": W}
    for keep in (0.999, 0.99, 0.98):
        A[f"{100 * (1 - keep):.1f}% of everything"] = (np.sqrt(keep) * W + np.sqrt(1 - keep) * draw(g)).astype("f")
    for name, (pool, k) in pools.items():
        m = np.zeros((N, 432), bool)
        np.put_along_axis(m, np.stack([g.permutation(pool)[:k] for _ in range(N)]), True, 1)
        A[name] = np.where(m, draw(g), W)
    ages = (512, 1024, 2048, 4096)
    _, c, S = race(pack(np.concatenate(list(A.values()))), 2, end=16384, keep=ages)
    w = np.stack([np.concatenate(list(A.values())), *(S[a][:, 0] for a in ages)], 1).reshape(len(A), N, 5, 432)
    dist = np.linalg.norm(w - w[:1], axis=-1)
    np.savez_compressed(sys.argv[2], names=list(A), base=z["base"], curves=c.reshape(len(A), N, -1), ages=(0, *ages), dist=dist, norm=np.linalg.norm(w[0], axis=-1))
