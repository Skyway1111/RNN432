"""Cheaper, independent trajectories from W0. All methods use 8,388,608 rows."""
import sys
import time

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from az import learner
from az.native import kernel, INT, F32
from paths import BASE, BIN, DEV, H, ROOT, TMP, budget, sha

ROWS = H*256
LAYOUT = {
    "U": ((H, 256),),                       # equal rows at every step
    "F": ((4096, 640), (8192, 384), (16384, 256), (H, 128)),
    "C": ((H, 512),),                       # one gradient for two successive steps
    "Q": ((H, 256),),                       # iid
}


def balanced(rows):
    """Consecutive 90-row groups cover all ordered top pairs exactly once."""
    pairs = np.transpose(np.where(~np.eye(10, dtype=bool)))
    rng = np.random.default_rng(BASE + 3100)
    rng.shuffle(pairs)
    m = (rows + 89)//90
    x = np.empty((m, 90, 10), np.float32)
    for k, (a, b) in enumerate(pairs):
        h = qmc.Sobol(12, seed=BASE+3000+k).random_base2((m-1).bit_length())[:m]
        top = np.maximum(h[:, 10], 2**-31)**.1
        nxt = top * np.maximum(h[:, 11], 2**-31)**(1/9)
        u = h[:, :10]*nxt[:, None]
        u[:, a], u[:, b] = top, nxt
        x[:, k] = ndtri(np.maximum(u, 2**-53))
    return x.reshape(-1, 10)[:rows]


def grid(tag, rows=ROWS):
    if tag == "Q":
        return np.random.default_rng(BASE+3200).standard_normal((rows, 10), dtype=np.float32)
    return balanced(rows)


def two():
    return kernel(ROOT / "stride.cpp", "paired", (F32, INT, INT, INT, F32),
                  "-march=native", "-mprefer-vector-width=512", "-fno-math-errno",
                  "-fno-strict-aliasing")


def batches(tag, flat, horizon=H):
    stride = 2 if tag == "C" else 1
    out = []
    start = offset = 0
    for stop, n in LAYOUT[tag]:
        while start < min(horizon, stop):
            end = offset + BIN//stride*n
            x = flat[offset:end].reshape(-1, n, 10).transpose(0, 2, 1).copy()
            assert len(x) == BIN // stride
            out.append(x)
            offset = end
            start += BIN
    if horizon == H:
        assert offset == ROWS
    return out


def run(w0, seq, tag):
    state = np.zeros((3, 432), np.float32)
    state[0] = w0
    out = []
    coarse = two() if tag == "C" else None
    for j, x in enumerate(seq):
        if coarse:
            coarse(state, j*BIN, len(x), x.shape[-1], x)
        else:
            learner.advance(state, j*BIN, x)
        out.append(state.copy())
    return np.stack(out)


def check():
    from az import zoo
    test = balanced(640*BIN)
    assert np.isfinite(test).all()
    pair = np.argsort(test[:900], axis=1)[:, -2:]
    assert len(np.unique(pair[:90], axis=0)) == 90
    assert np.all(pair.reshape(10, 90, 2) == pair[:90])
    w0 = learner.initial(BASE+8000)[0]
    for tag in LAYOUT:
        seq = batches(tag, test, BIN)
        a = run(w0, seq, tag)
        assert np.isfinite(a).all()
        if tag == "C":
            st = learner.initial(BASE+8000)
            two()(st, 0, 1, 512, seq[0][:1])
            oracle = zoo.training(zoo.initialize(BASE + 8000).double())
            import torch
            x = torch.from_numpy(seq[0][0].T.copy()).double()
            # First LR is zero, so the next gradient on the same data is unchanged.
            for _ in range(2):
                zoo.update(oracle, x, x.argsort(1)[:, -2])
            err = np.max(abs(st-zoo.snapshot(oracle)), axis=1)
            print("two ticks max |W,m,v| vs independent torch", err)
            assert err.max() < 1e-6
        t = time.process_time()
        assert np.array_equal(a, run(w0, seq, tag))
        print(tag, "512 CPU", time.process_time()-t, sha(a), budget())


def paths(name, tag, ids):
    t = time.process_time()
    starts = np.stack([learner.initial(BASE+int(i))[0] for i in ids])
    print(name, tag, "W0", starts.shape, sha(starts), "setup CPU", time.process_time()-t)
    np.save(TMP/f"{name}0.npy", starts)
    t = time.process_time()
    seq = batches(tag, grid(tag))
    print(tag, "grid CPU", time.process_time()-t, budget())
    t = time.process_time()
    outputs = []
    for j, w0 in enumerate(starts):
        a = run(w0, seq, tag)
        assert np.isfinite(a).all()
        outputs.append(a)
        if j == 0 or (j+1)%8 == 0:
            print(name, tag, j+1, "per path CPU", round((time.process_time()-t)/(j+1), 4), budget())
    arr = np.stack(outputs)
    np.save(TMP/f"{name}{tag}.npy", arr)
    print(name, tag, arr.shape, sha(arr), "simulation CPU", time.process_time()-t, budget())


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        name, tags, n = sys.argv[1:]
        for k in tags:
            paths(name, k, DEV if name == "dev" else np.arange(int(n)))
