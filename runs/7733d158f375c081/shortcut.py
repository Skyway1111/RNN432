"""Make the size of a single input a better or worse clue to its rank during early training only."""
import sys
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fast import STEP, accuracy, pack, update

SWITCH, END = 4096, 16384


def shift(x, e, kind, dose):
    if kind == "offset":
        return x + dose * e[..., None]
    if kind == "steady":
        s = cp.partition(x, -2, axis=-1)[..., -2]
        return x - dose * (s - 1)[..., None]
    if kind == "scale":
        return x * cp.exp(dose * e[..., None])
    return x


ARMS = {"ordinary": ("none", 0), "offset 0.5": ("offset", 0.5), "offset 1": ("offset", 1.0), "steadied 35%": ("steady", 0.35), "steadied 70%": ("steady", 0.7), "scaled": ("scale", 0.7)}

if __name__ == "__main__":
    W = np.random.default_rng(5780000).uniform(-0.25, 0.25, (1024, 432)).astype("f")
    curves, states = [], []
    for kind, dose in ARMS.values():
        S = cp.asarray(pack(W))
        g, e, q = cp.random.default_rng(41), cp.random.default_rng(42), cp.random.default_rng(43)
        c, k = [], []
        for t in range(0, END, 4):
            x, z = g.standard_normal((4, 1024, 10), dtype=cp.float32), e.standard_normal((4, 1024), dtype=cp.float32)
            update(S, t, shift(x, z, kind, dose) if t < SWITCH else x)
            if (t + 4) % STEP == 0:
                c.append(accuracy(S, q.standard_normal((32768, 10), dtype=cp.float32)))
                if t + 4 in (1024, 2048, 4096, 8192, 16384):
                    k.append(S.get()[:, 0])
        curves.append(np.array(c).T)
        states.append(np.stack(k, 1))
        print(kind, dose, "done", flush=True)
    np.savez_compressed(sys.argv[1], arms=list(ARMS), curves=np.stack(curves).astype("f"), states=np.stack(states), W=W)
