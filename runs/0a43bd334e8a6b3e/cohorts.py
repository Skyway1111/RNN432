"""Two disjoint standardized ARC cohorts and independent perturbations."""

from functools import cache
from hashlib import sha256
from pathlib import Path
import os

import numpy as np
from center import TMP

OUT = Path(os.environ.get("REPORT_DIR", TMP / "out"))
STARTS = 192
M = (16, 8, 1)
SCALES = np.array([0.002, 0.004])
LEVELS = (1, 2, 4, 8)


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def save(name, **values):
    OUT.mkdir(parents=True, exist_ok=True)
    file = OUT / (name + ".npz")
    with file.with_suffix(".part").open("wb") as f:
        np.savez_compressed(f, **values)
    file.with_suffix(".part").replace(file)
    print(
        name, [(k, np.shape(v), digest(v)[:12]) for k, v in values.items()], flush=True
    )


def read(name):
    with np.load(OUT / (name + ".npz"), allow_pickle=False) as z:
        return dict(z)


@cache
def checkpoints():
    with np.load(TMP / "ordinary.npz") as z:
        assert np.array_equal(z["init"], 2160000 + np.arange(192))
        assert z["steps"][-1] == 1048576
        one = z["W"]
        assert (
            digest(one)
            == "fbaeef2fb7be5b03a233cb68c579144e9c22ccdeb4f555b0c6af1cc1a9882281"
        )
    with np.load(TMP / "late.npz") as z, np.load(TMP / "prefix.npz") as pre:
        assert np.array_equal(z["arms"], ["N", "D", "C", "D/C"])
        assert pre["steps"][-1] == z["steps"][0] == 65536 and z["steps"][-1] == 1048576
        arms = [list(pre["arms"]).index(t) for t in z["arms"]]
        w = z["w"]
        np.testing.assert_array_equal(w[:, :, 0], pre["w"][:192, arms])
        assert (
            digest(w[:, 0, -1])
            == "d8be1cbd0ddfa9a88d2aafadfe8dcd84d6af3b26ff4126d2777bcb09f76f5d16"
        )
    q = np.concatenate([one[:, None], w[:, :3, -1]], 1).astype(float)
    assert q.shape == (192, 4, 432) and np.isfinite(q).all()
    assert len(np.unique(q.reshape(-1, 432), axis=0)) == q.size // 432
    return q


def weights(group, begin=0, end=192):
    if group == 2:
        return np.ascontiguousarray(checkpoints()[begin:end, :, None])
    bas = checkpoints()[begin:end, group]
    noise = np.array(
        [
            np.random.default_rng([(2430000, 2435010)[group], b]).standard_normal(
                (M[group], 432)
            )
            for b in range(begin, end)
        ]
    )
    return bas[:, None, None] + SCALES[None, :, None, None] * noise[:, None]


def names(group):
    if group == 2:
        return ["ordinary", "paired_N", "paired_D", "paired_C"]
    return ["002", "004"]


if __name__ == "__main__":
    for g in range(3):
        arr = weights(g)
        print(g, arr.shape, digest(arr))

# Column ordering in raw numerical forecasts and timing records.
METHOD = (
    "live",
    "area",
    "flow",
    "refine",
    "line",
    "center",
    "fastcenter",
    "stationary",
    "fixed",
    "points",
    "two",
    "single",
    "geometry",
    "plain",
    "wide",
    "lattice",
    "lattice4",
    "lattice8",
    "lattice8f",
)
FRESH = ("gcc64K4", "gcc64K8", "clang64", "gcc32K4", "gcc32K8", "clang32")
METHODS = (
    "live",
    "area",
    *FRESH,
    "center",
    "flow",
    "refine",
    "line",
    "points",
    "two",
    "fixed",
    "lattice",
    "lattice4",
    "lattice8",
    "lattice8f",
)
WIDTH = np.array([8, 16])


def resize(size, clocks):
    # The timed solver is first in either layout, including an area-only race.
    assert clocks.shape[-1] in (7, len(METHODS))
    first = 1 if clocks.shape[-1] == 7 else 2
    ratio = np.median(
        clocks[..., :1] / clocks[..., first : first + 6], axis=(0, 1)
    ).reshape(2, 3)
    return (np.ceil(size * ratio.max(1) / WIDTH) * WIDTH).astype(int)
