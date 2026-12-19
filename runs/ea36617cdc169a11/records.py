"""Keep precommitted numeric forecasts separate from subsequent trajectories."""
from hashlib import sha256
from pathlib import Path
import os
import sys

import numpy as np

from train import ROOT, TMP

FOLDER = TMP if "--dev" in sys.argv else ROOT
DEV = FOLDER == TMP
if os.environ.get("SLOPE_REBUILD") == "1" and not DEV:
    FOLDER = TMP / "rebuild"
    FOLDER.mkdir(exist_ok=True)


def digest(data):
    h = sha256()
    for k, v in sorted(data.items()):
        x = np.ascontiguousarray(v)
        h.update(str((k, x.dtype, x.shape)).encode())
        h.update(x.tobytes())
    return h.hexdigest()


def save(name, **data):
    for k, v in data.items():
        if np.asarray(v).dtype.kind == "f" and not np.isfinite(v).all():
            raise ValueError(k)
    path = FOLDER / (name + ".npz")
    np.savez_compressed(path, **data)
    print(name, "rows", len(data["seed"]), digest(data), flush=True)


def load(name):
    with np.load(FOLDER / (name + ".npz")) as f:
        return dict(f)


def xy(w):
    a = np.maximum(np.abs(w[..., :2]), 1.e-15)
    p = np.maximum(np.abs(w[..., 8:]-w[..., 6:8]), 1.e-15)
    s = np.sign(w[..., 0])
    return s*np.log(a[..., 0]/a[..., 1]), s*np.log(p[..., 0]/p[..., 1])


def stats(w):
    x, y = xy(w)
    s = (np.abs(w[..., :2]*(w[..., 8:]-w[..., 6:8]))).sum(-1)
    return x+y, 1/(1+np.exp(-x-y)), x, y, s


if __name__ == "__main__":
    for p in sorted(ROOT.glob("*.npz")):
        data = load(p.stem)
        label = digest(data)
        print(p.stem, "rows", len(data["seed"]), label)
        if FOLDER != ROOT:
            with np.load(p) as expected:
                original = dict(expected)
            if digest(original) != label:
                for k, value in original.items():
                    if value.dtype.kind == "f":
                        np.testing.assert_allclose(data[k], value, rtol=1.e-7, atol=1.e-8)
                    else:
                        np.testing.assert_array_equal(data[k], value)
                print(p.stem, "within tolerance but digest differs")
