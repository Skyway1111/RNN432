"""Private designs, immutable arrays and reproducible forks."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
WORK = ROOT/".cache"
WORK.mkdir(exist_ok=True)
AGE = 4096
END = 128
D = 432
A, R, O = slice(16), slice(16,272), slice(272,None)
DEN = 28*13/10260
UNIT = np.eye(10)


def seed(i, stream):
    """Nonnegative indices are held out. Negative indices are pilots."""
    assert -32 <= i < 160 and 0 <= stream <= 16
    value = 2117000 + stream*50 - 1-i if i < 0 else 2100000 + stream*1000 + i
    assert 2100000 <= value <= 2119999
    return value


def panel(i, j):
    assert 0 <= j < 1000
    return (2118000 if i < 0 else 2114000) + j


def digest(arrays):
    h = sha256()
    for name, a in sorted(arrays.items()):
        x = np.ascontiguousarray(a)
        h.update(f"{name} {x.dtype} {x.shape}".encode())
        h.update(x)
    return h.hexdigest()


def file(stage, i):
    return WORK/f"{stage}{i}.npz"


def read(stage, i):
    with np.load(file(stage,i)) as z:
        return dict(z)


def write(stage, i, **arrays):
    for k,a in arrays.items():
        if not np.isfinite(a).all():
            raise ArithmeticError((stage,i,k))
    f = file(stage,i)
    tmp = f.with_suffix(".tmp.npz")
    np.savez(tmp,**arrays)
    tmp.replace(f)
    print("saved",stage,i,digest(arrays),f"{process_time():.4f}")


def stamp(stage, n):
    h=sha256()
    for i in range(n):
        h.update(digest(read(stage,i)).encode())
    print("locked",stage,n,h.hexdigest())


def normal(seed, n):
    return np.random.default_rng(seed).standard_normal((n,10))


def answer(x):
    return x.argsort(axis=1,kind="stable")[:, -2]


def center(z):
    return z-z.mean(-1,keepdims=True)


def dot(x,y):
    return np.einsum("...i,...i->...",x,y)


if __name__ == "__main__":
    for s in sys.argv[2:]:
        stamp(s,int(sys.argv[1]))
