"""Frozen weights, arithmetic caps and public layouts. Run from the checkout root."""
import hashlib
from functools import cache
from pathlib import Path
from typing import NamedTuple

import numpy as np

ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
AGES = (4096, 32768, 65536, 131072, 524288)
GROUPS = (("final", 0.), ("final", .002), ("final", .004)) + tuple(
    (key, sigma) for key in (*map(str, AGES), "active.J", "active.K", "late0.J", "late0.K")
    for sigma in (0., .002))
NS = (192,)*13+(64,)*8
CAPS = np.array([900_000, 1_800_000, 3_600_000, 7_200_000, 14_400_000, 28_800_000,
                 57_600_000, 100_000_000, 230_400_000])
RANK = (0, 1, 2, 3, 4, 5, 6, 8)
GAP = tuple(range(8))
LEVEL = 900_000
STREAM = np.random.default_rng


class W(NamedTuple):
    Wi: np.ndarray
    Wh: np.ndarray
    Wo: np.ndarray

    def flat(self):
        return np.concatenate((self.Wi, self.Wh.ravel(), self.Wo.ravel()))


def unpack(flat):
    assert flat.shape == (432,) and flat.flags.c_contiguous
    return W(flat[:16], flat[16:272].reshape(16, 16), flat[272:].reshape(10, 16))


@cache
def matrices():
    with np.load(CACHE/"ordinary.npz") as z:
        np.testing.assert_array_equal(z["init"], 2160000+np.arange(192))
        assert z["steps"][-1] == 1048576
        old = z["earlier"]
        ws = {"final": z["W"]}
        for age in AGES:
            j, = np.where(z["steps"] == age)[0]
            ws[str(age)] = old[:, j]
    for name, step in (("active", 65536), ("late0", 1048576)):
        with np.load(CACHE/(name+".npz")) as z:
            assert z["steps"][-1] == step
            a = z["w"]
            for arm in ("J", "K"):
                j, = np.where(z["arms"] == arm)[0]
                ws[name+"."+arm] = a[:64, j, -1]
    return ws


def weights(g, i):
    name, sigma = GROUPS[g]
    assert 0 <= i < NS[g]
    flat = matrices()[name][i].astype(np.float64)
    if sigma:
        flat += sigma*STREAM([2240000, i]).standard_normal(432)
    return unpack(flat)


def dev(i=0):
    name = ("example", "s0", "s1", "s2", "s3", "s4")[i % 6]
    with np.load("data/models.npz") as z:
        flat = np.concatenate([z[name+"."+k].ravel() for k in W._fields])
    return unpack(flat+.002*STREAM([2250000, i]).standard_normal(432))


def sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def stack(records):
    return {k: np.stack([r[k] for r in records]) for k in records[0]}


def write(path, **data):
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(path)


def digest(data):
    h = hashlib.sha256()
    for k in sorted(data):
        a = np.ascontiguousarray(data[k])
        h.update(f"{k} {a.dtype} {a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def read(path):
    with np.load(path) as z:
        return dict(z)
