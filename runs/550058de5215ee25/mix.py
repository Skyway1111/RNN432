"""usage: mix.py OUT FAMILIES COUNT PART PARTS START [START ...]   At 4,096 build random mixtures of the two siblings furthest apart in later accuracy.
Each unit's input weight, incoming recurrent row and readout column comes from one of them at random: 48 groups. Train all on a new future."""
import sys

from common import *


def groups():
    g = np.zeros(432, int)
    g[:16] = np.arange(16)
    g[16:272] = 16 + np.repeat(np.arange(16), 16)
    g[272:] = 32 + np.tile(np.arange(16), 10)
    return g


if __name__ == "__main__":
    G, n, part, parts = groups(), *map(int, sys.argv[3:6])
    for s in map(int, sys.argv[6:]):
        z = np.load(f"{sys.argv[2]}/family-{s}.npz")
        S, F = z["s4096"], z["acc"][:, -9:].mean(1)
        a, b = int(F.argmin()), int(F.argmax())
        g = np.random.default_rng([5830500, s])
        M = np.concatenate([np.zeros((1, 48)), np.ones((1, 48)), *(np.stack([m, 1 - m]) for m in g.integers(0, 2, (n // 2, 48)))]).astype(bool)[part::parts]
        acc, _ = live([np.where(m[G], S[b], S[a]) for m in M], 5910000 + s, 4096)
        np.savez(f"{sys.argv[1]}/mix-{s}-{part}.npz", M=M, F=acc.mean(1), pair=(a, b), gap=F[b] - F[a])
        print(s, part, round(float(F[b] - F[a]), 3), flush=True)
