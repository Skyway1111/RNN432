"""Shake single networks many ways at the fork and time what each shake was worth."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fast import race

fork, out, nets, copies, size = np.load(sys.argv[1]), sys.argv[2], 8, 1024, 0.04
g = np.random.default_rng(5795000)
D = g.standard_normal((nets, 2, copies, 432)).astype("f")
S = fork[:nets]
D *= size * np.linalg.norm(S[:, 0], axis=1)[:, None, None, None] / 432 ** 0.5
D[:, :, 0] = 0
C, mid = [], []
for s in range(2):
    A = np.repeat(S[:, None], copies, 1)
    A[:, :, 0] += D[:, s]
    _, c, k = race(A.reshape(-1, 3, 432), 61 + s, start=4096, end=16384, keep=(8192,))
    C.append(c.reshape(nets, copies, -1))
    mid.append(k[8192][:, 0].reshape(nets, copies, 432))
    print("stream", s, "done", flush=True)
np.savez(out, S=S, D=D, curves=np.stack(C, 1).astype("f"), mid=np.stack(mid, 1))
