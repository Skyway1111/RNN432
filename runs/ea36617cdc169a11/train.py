"""Native training, paired interventions, and polar population prefix predictions."""
import ctypes
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from hashlib import sha256
from pathlib import Path
import os
import subprocess

import numpy as np
from scipy.special import expit

from az import centers as c, overlap as o, response, tiny
from az.native import F64, I32, INT

ROOT = Path(__file__).resolve().parent
TMP = ROOT / "_ext"
TMP.mkdir(exist_ok=True)
assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["OPENBLAS_NUM_THREADS"] == "1"
assert os.environ["OMP_NUM_THREADS"] == "2"
NATIVE = (9, 9, 9, 0, 0)
AGE = 65536


@cache
def cpp():
    flags = ["-std=c++17", "-O3", *o.FLAGS, "-mprefer-vector-width=512", "-fPIC", "-shared"]
    files = [ROOT / "step.cpp", ROOT / "polar.h", ROOT.parent.parent / "az/tiny.cpp"]
    key = sha256(str(flags).encode() + b"".join(p.read_bytes() for p in files)).hexdigest()[:20]
    so = TMP / (key + ".so")
    if not so.exists():
        subprocess.run(["g++", *flags, files[0], "-o", so], check=True)
    lib = ctypes.CDLL(str(so))
    for f, args in [(lib.run, [INT, INT, F64, F64, F64, I32, F64]),
                    (lib.check_split, [INT, F64, F64, F64]),
                    (lib.early, [INT, INT, F64, F64, F64]), (lib.population, [INT, F64, F64, F64])]:
        f.argtypes, f.restype = args, None
    return lib


@cache
def rule():
    x, weight = np.polynomial.legendre.leggauss(128)
    r = 6 * (1 + x)
    mass = 6 * weight * r * np.exp(-.5 * r**2)
    y = np.arange(-4095, 4096) / 4096
    f = r * expit((y / (1 - abs(y)))[:, None] * r)
    return np.vstack([[0., 0.], np.column_stack([f @ mass, (f * f) @ mass]), [np.sqrt(np.pi/2), 2.]])


@cache
def rates():
    t = np.arange(1, AGE + 1)
    return np.c_[response.rates(2, 0, AGE), 1 / (1 - .9**t), 1 / np.sqrt(1 - .999**t)]


def initial(seeds):
    states = np.zeros((len(seeds), 3, 10))
    for i, seed in enumerate(seeds):
        states[i, 0] = tiny.initial(int(seed))
    return states


def early(start, age=0, end=2048):
    state = start.copy(order="C")
    assert state.shape == (len(state), 3, 10) and 0 <= age < end <= AGE
    cpp().early(end - age, len(state), rates()[age:], rule(), state)
    assert np.isfinite(state).all()
    return state


def suffix(state, age, stops, cfg, key):
    state = state.copy(order="C")
    arms = len(state)
    cfg = np.ascontiguousarray(cfg, dtype=np.int32)
    assert state.shape == (arms, 3, 10) and cfg.shape == (arms, 5)
    assert np.isin(cfg[:, :2], [-1, 0, 1, 9]).all() and np.isin(cfg[:, 2], [-1, 0, 1, 2, 3, 9]).all()
    assert np.isin(cfg[:, 3], [0, 1, 2]).all() and np.isin(cfg[:, 4], [0, 1, 2, 3]).all()
    info = np.zeros((arms, 7))
    rng = np.random.default_rng(key)
    snapshots = []
    for stop in stops:
        assert age < stop <= AGE
        while age < stop:
            k = min(256, stop - age)
            x = rng.standard_normal((k, 2, 1024))
            cpp().run(k, arms, rates()[age:], x, state, cfg, info)
            age += k
        assert np.isfinite(state).all()
        snapshots.append(state.copy())
    return np.stack(snapshots, 1), info


def train(seeds, states, age, stops, cfg, stream):
    cpp()
    rates()
    assert len(seeds) == len(states)
    def work(i):
        return suffix(states[i], age, stops, cfg, [int(seeds[i]), stream])
    results = []
    with ThreadPoolExecutor(1) as pool:
        for i in range(0, len(seeds), 2):
            pending = pool.submit(work, i + 1) if i + 1 < len(seeds) else None
            results.append(work(i))
            if pending is not None:
                results.append(pending.result())
    return tuple(np.stack(a) for a in zip(*results))
