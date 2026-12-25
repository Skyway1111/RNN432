"""Three stages: grow newborns to the fork, push each trait up and down, race everyone on the same later data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
stage, out, seed, first, second, age = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
only = sys.argv[7].split(",") if len(sys.argv) > 7 else None
N = 1024
if stage == "grow":
    from fast import pack, race

    W = np.random.default_rng(seed).uniform(-0.25, 0.25, (N, 432)).astype("f")
    np.save(out / "fork.npy", race(pack(W), first, end=age, keep=(age,))[2][age])
elif stage == "push":
    from traits import push, values

    W = np.load(out / "fork.npy")[:, 0]
    spread = {k: v.std() for k, v in values(W, seed + 1).items()}
    names = only or [*spread, "random"]
    np.savez(out / "pushed.npz", names=names, W=np.stack([[push(W, k, s, seed + 2, float(spread.get(k, 0))) for s in (1, -1)] for k in names]), spread=[spread.get(k, 0) for k in names])
elif stage == "race":
    from fast import race

    S, z = np.load(out / "fork.npy"), np.load(out / "pushed.npz")
    P = z["W"].reshape(-1, 432)
    A = np.concatenate([np.repeat(S[None], len(P) // N, 0).reshape(-1, 3, 432), S])
    A[: len(P), 0] = P
    _, c, k = race(A, second, start=age, end=16384, keep=(2 * age,))
    np.savez_compressed(out / "raced.npz", names=z["names"], spread=z["spread"], pushed=c[: len(P)].reshape(len(z["names"]), 2, N, -1), intact=c[len(P) :], later=k[2 * age][: len(P), 0].reshape(len(z["names"]), 2, N, 432), age=age)
