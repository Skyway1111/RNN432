"""Unselected ARC cohorts. Time is completed updates, never sequences."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch as th

from az import zoo

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache"
END = 2**20
STEPS = np.array([0, 16384, 65536, END])
DEV = 5170000
BASE = 16384
THRESHOLDS = np.array([2e-4, 2e-4, 2e-6, 2e-4])
th.set_num_threads(1)
th.set_num_interop_threads(1)


def cohorts(name):
    if name == "ordinary":
        return np.arange(5300000, 5300192), np.full(192, BASE)
    assert name == "transfer"
    warm = np.random.default_rng(5179999).permutation(np.repeat([8192, 32768], 24))
    return np.arange(5301000, 5301048), warm


def initial(seeds):
    w = np.stack([zoo.flat(zoo.initialize(int(i))) for i in seeds]).astype('f')
    z = np.zeros_like(w)
    return np.stack([w, z, z], 1)


def rates(warm):
    t = np.arange(END, dtype=float)
    return (.01 * np.minimum(1, t/warm) * np.maximum(.01, .01**(2*t/END))).astype('f')


def digest(x):
    return sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def filehash(path):
    return sha256(path.read_bytes()).hexdigest()
