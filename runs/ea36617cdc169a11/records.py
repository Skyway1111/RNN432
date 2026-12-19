"""Keep precommitted numeric forecasts separate from subsequent trajectories."""
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

from train import ROOT, TMP

FOLDER = TMP if "--dev" in sys.argv else ROOT
DEV = FOLDER == TMP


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
