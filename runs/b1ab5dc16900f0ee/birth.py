"""Keep one aspect of a random start, redraw the rest, and see how much of its fate survives."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from fast import pack, race

N = 1024
IN, REC, OUT = slice(0, 16), slice(16, 272), slice(272, 432)


def draw(g, n=N):
    return g.uniform(-0.25, 0.25, (n, 432)).astype("f")


def touching(units):
    """Weights whose hidden units all lie in the kept set, for a boolean (learners, 16) mask."""
    n = len(units)
    return np.concatenate([units, (units[:, :, None] & units[:, None]).reshape(n, 256), np.repeat(units[:, None], 10, 1).reshape(n, 160)], 1)


def aspects(W, g):
    new = lambda: draw(g)
    a, O = W[:, IN], W[:, OUT].reshape(-1, 10, 16)
    gain = abs(a) * np.linalg.norm(O - O.mean(1, keepdims=True), axis=1)
    top = np.argsort(np.argsort(-gain, 1), 1) < 8
    loop = np.zeros(432, bool)
    loop[16 + 17 * np.arange(16)] = True
    turn = lambda keep: np.sqrt(keep) * W + np.sqrt(1 - keep) * new()
    return {
        "everything": W,
        "all signs": np.sign(W) * abs(new()),
        "all magnitudes": abs(W) * np.sign(new()),
        "8 strongest neurons": np.where(touching(top), W, new()),
        "8 weakest neurons": np.where(touching(~top), W, new()),
        "all but self loops": np.where(loop, new(), W),
        "95% of everything": turn(0.95),
        "80% of everything": turn(0.80),
    }


def fate(curve):
    return curve[:, 23:32].mean(1)


if __name__ == "__main__":
    g = np.random.default_rng(5750000)
    W = draw(g)
    A = aspects(W, g)
    base = [race(pack(W), s, end=16384)[1] for s in (1, 3)]
    print("bases done", flush=True)
    c = race(pack(np.concatenate(list(A.values()))), 2, end=16384)[1].reshape(len(A), N, -1)
    np.savez_compressed(sys.argv[1], W=W, base=base, names=list(A), curves=c)
