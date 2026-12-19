"""Private run storage, seeds and common conventions."""
from hashlib import sha256
from pathlib import Path
from time import process_time
from functools import lru_cache
import os

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["OPENBLAS_NUM_THREADS"] == "1"
ROOT = Path(__file__).resolve().parent
WORK = ROOT/".cache"
AGE, CUT, T = 4096, 4160, 16
R = slice(16, 272)
TEACHERS = ("Z", "N")
TIMES = (4, 8, 16)
D = 432


def rates(t0, steps):
    return np.array([.01*(min(1., t/16384)*max(.01, .01**(2*t/2**20))) for t in range(t0, t0+steps)])


PRE = rates(AGE, CUT-AGE)
POST = rates(CUT, 64)


def seed(i, stream=0):
    """-1,-2,... development, 0,1,... held."""
    assert -40 <= i < 160 and stream in range(5)
    s = 2037000+stream*100-1-i if i < 0 else 2020000+stream*1000+i
    assert 2020000 <= s < 2040000
    return int(s)


def panel(i, j):
    assert 0 <= j < 900
    return (2038000 if i < 0 else 2025000)+j


@lru_cache(48)
def sobol(s, power):
    assert 2020000 <= s < 2040000
    return ndtri(qmc.Sobol(10, scramble=True, seed=s).random_base2(power))


def digest(data):
    h = sha256()
    for k, a in sorted(data.items()):
        a = np.ascontiguousarray(a)
        h.update(f"{k} {a.dtype} {a.shape}".encode())
        h.update(a)
    return h.hexdigest()


def log(*args):
    print(f"{process_time():.3f}s", *args, flush=True)


def path(stage, i):
    return WORK/f"{stage}{i}.npz"


def read(stage, i):
    with np.load(path(stage, i)) as f:
        return dict(f)


def write(stage, i, **data):
    for k, a in data.items():
        if not np.isfinite(a).all():
            raise FloatingPointError((stage, i, k))
    target = path(stage, i)
    tmp = target.with_suffix(".tmp.npz")
    np.savez(tmp, **data)
    tmp.replace(target)
    log(stage, i, digest(data))


def stamp(stage, n):
    h = sha256()
    for i in range(n):
        h.update(digest(read(stage, i)).encode())
    print("SHA256", stage, n, h.hexdigest())


if __name__ == "__main__":
    import sys
    for stage in sys.argv[2:]:
        stamp(stage, int(sys.argv[1]))
