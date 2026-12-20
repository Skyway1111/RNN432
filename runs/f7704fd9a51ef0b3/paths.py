"""Replay FP32 learners, retaining the Adam state every 512 updates."""
import argparse
import hashlib
import resource
import time
from pathlib import Path

import numpy as np
from az import learner

ROOT = Path(__file__).resolve().parent
TMP = ROOT / ".tmp"
TMP.mkdir(exist_ok=True)
H = 32768
BIN = 512
CUTS = np.array([1024, 2048, 4096, 8192, 16384, 32768])
IDX = CUTS // BIN - 1
DEV = np.arange(500, 524)
BASE = 5570000


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def budget():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return f"cpu={time.process_time():.3f} peakKiB={r.ru_maxrss}"


def ordinary(i, rep, steps=H):
    assert rep in (1, 2)
    state = learner.initial(BASE + int(i))
    rng = np.random.default_rng(BASE + 1000 * rep + i)
    out = []
    for start in range(0, steps, BIN):
        x = rng.standard_normal((BIN, 10, 1024), dtype=np.float32)
        learner.advance(state, start, x)
        out.append(state.copy())
    return np.stack(out)


def check():
    import torch
    from az import zoo
    init = BASE + 8000
    state = learner.initial(init)
    ref = zoo.training(zoo.initialize(init))
    x = np.random.default_rng(init + 1).standard_normal((8, 10, 1024), dtype=np.float32)
    assert np.array_equal(state[0], zoo.flat(ref[0]))
    learner.advance(state, 0, x)
    for b in x:
        t = torch.from_numpy(b.T.copy())
        zoo.update(ref, t, t.sort(dim=1, stable=True).indices[:, -2])
    err = np.max(abs(state - zoo.snapshot(ref)), axis=1)
    print("8 ordinary steps max |W,m,v| diff vs torch", err)
    assert (err < [1.e-6, 5.e-7, 5.e-8]).all()
    t = time.process_time()
    a = ordinary(501, 1, 1024)
    print("1024 CPU", time.process_time()-t, sha(a))
    assert np.array_equal(a, ordinary(501, 1, 1024))
    print("Exact stream bitwise replay pass", budget())


def targets(ids, rep, name):
    start = time.process_time()
    states = []
    for j, i in enumerate(ids):
        x = ordinary(i, rep)
        assert np.isfinite(x).all()
        states.append(x)
        if (j+1) % 4 == 0 or j == 0:
            print(f"{name} sibling {rep} {j+1}/{len(ids)} cost {(time.process_time()-start)/(j+1):.4f}/path", budget(), flush=True)
    a = np.stack(states)
    np.save(TMP/f"{name}{rep}.npy", a)
    print(name, rep, a.shape, sha(a), "training CPU", time.process_time() - start, budget())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job", choices=["check", "dev", "test"])
    p.add_argument("size", nargs="?", type=int)
    p.add_argument("rep", nargs="?", type=int, default=1)
    a = p.parse_args()
    if a.job == "check":
        check()
    else:
        targets(DEV if a.job == "dev" else np.arange(a.size), a.rep, a.job)
