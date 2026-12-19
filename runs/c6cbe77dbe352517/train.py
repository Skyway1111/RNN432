"""Fresh ordinary ARC networks. Save only FP32 checkpoints and reproducibility hashes."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import os
import sys

import numpy as np
import torch

from az import zoo

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
AGES = [1024, 4096, 16384, 65536]
N = 80
LATE = 8


def digest(arr):
    return sha256(arr.tobytes()).hexdigest()


def run(i, fixture=False):
    init, seed = (1879010, 1879011) if fixture else (1860000+i, 1861000+i)
    state = zoo.training(zoo.initialize(init))
    net = state[0]
    rng = torch.Generator().manual_seed(seed)
    samples = []
    at = [128, 1024, 2048] if fixture else AGES[:4 if i < LATE else 3]
    start = process_time()
    for step in range(1, at[-1]+1):
        x = torch.randn(1024, 10, generator=rng)
        zoo.update(state, x, x.sort(dim=1, stable=True).indices[:, -2])
        if step in at:
            samples.append(zoo.flat(net).astype(np.float32))
            assert np.isfinite(samples[-1]).all()
    weights = np.stack(samples)
    threads = len(os.listdir("/proc/self/task"))
    assert threads <= 2 and weights.shape == (len(at), 432)
    print("fixture" if fixture else "trained", init, seed, step, digest(weights),
          "threads", threads, "cpu", round(process_time()-start, 3), flush=True)
    return weights


def check():
    assert not torch.cuda.is_available()
    a = run(0, True)
    np.testing.assert_array_equal(run(0, True), a)
    print(torch.__version__, np.__version__, "fixture deterministic")


if __name__ == "__main__":
    CACHE.mkdir(exist_ok=True)
    args = sys.argv[1:]
    if args == ["check"]:
        check()
    elif args == ["pack"]:
        data = {str(1860000+i): np.load(CACHE / f"w{i}.npy") for i in range(N)}
        for i, w in enumerate(data.values()):
            assert w.shape == (3+(i<LATE), 432) and w.dtype == np.float32
        np.savez_compressed(ROOT / "ordinary.npz", **data)
        print("packed", N, LATE, "sha", sha256((ROOT/"ordinary.npz").read_bytes()).hexdigest())
    else:
        begin, end = map(int, args)
        assert not torch.cuda.is_available() and 0 <= begin < end <= N
        for j in range(begin, end):
            np.save(CACHE / f"w{j}.npy", run(j))
