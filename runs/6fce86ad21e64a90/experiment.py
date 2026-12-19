"""Twin perturbations, reference Adam derivatives and interventions. CPU FP64 only."""
import argparse
import ctypes as ct
import hashlib
import json
import os
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from functools import cache
from pathlib import Path

import numpy as np
import torch

from az import tiny
from experiments.tiny_feedback import design

HERE = Path(__file__).resolve().parent
CUT, PREFIX, END, CHUNK = 1536, 8192, 16384, 512
STEP = 2.**-48
FLAGS = "-O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared"
REAL = "native sync-k sync-j plus minus length mean shift half".split()
VAR = "native mean shift mean-j fixed-den half".split()
RELEASE = np.array([[0, 0], [CUT, CUT]], np.int32)
MOVES = np.repeat(np.eye(2), 2, axis=0)*np.array([1, -1, 1, -1])[:, None]
DEV = [943034, 943040, 943075, 943097, 943128, 943151, 943391, 943436]


def digest(*args):
    h = hashlib.sha256()
    for value in args:
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


@cache
def build():
    with tempfile.TemporaryDirectory() as tmp:
        file = Path(tmp)/"paired.so"
        subprocess.run(["g++", *FLAGS.split(), HERE/"paired.cpp", "-o", file], check=True)
        lib = ct.CDLL(str(file))
    array = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
    ints = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
    lib.advance.argtypes = [ct.c_void_p] + [ct.c_int]*4 + [array]*4 + [ints]*2 + [array]*2
    lib.advance.restype = ct.c_int
    lib.inspect.argtypes = [array]*2+[ct.c_int]+[array]*2
    lib.inspect.restype = None
    return tiny._kernel(), lib


def panel(nflag, nctrl):
    chosen = [[], []]
    for base in range(980000, 996384, 512):
        seeds = np.arange(base, base+512)
        starts = np.stack([tiny.initial(int(s)) for s in seeds])
        sides, _ = design(starts)
        for s, start, y in zip(seeds, starts, sides):
            g = int(y[0] != y[1])
            if len(chosen[g]) < [nctrl, nflag][g]:
                chosen[g].append((s, start, y))
        if len(chosen[0]) == nctrl and len(chosen[1]) == nflag:
            break
    assert [len(v) for v in chosen] == [nctrl, nflag]
    seed, w, weak = map(np.stack, zip(*(chosen[1]+chosen[0])))
    radial, _ = design(w, "radial")
    return dict(seed=seed, w=w, weak=weak, radial=radial)


def initial(seed, w):
    train, _ = build()
    rng = np.random.default_rng(int(seed)+3100000)
    state = np.zeros((2, 3, 10))
    state[:, 0] = w
    out = np.empty((CHUNK, 2, 10))
    for t in range(0, CUT, CHUNK):
        data = rng.standard_normal((CHUNK, 2, 1024))
        train(t, CHUNK, 2, data, state, out, RELEASE)
    return state, rng


def advance(rng, start, stop, k, family, vec, ev, te, fork=None):
    train, lib = build()
    control = fork is not None
    if not control:
        fork = np.empty((2, 0))
    stats = np.zeros((2, (stop-start)//CHUNK, CHUNK//128, 20))
    error = np.zeros((2, 4))
    for b, t in enumerate(range(start, stop, CHUNK)):
        data = rng.standard_normal((CHUNK, 2, 1024))
        for arm in range(2):
            error[arm, 3] += lib.advance(train, t, CHUNK, int(k[arm]), int(control), data,
                                          family[arm], fork[arm], vec[arm], ev[arm], te[arm],
                                          stats[arm, b], error[arm])
    for a in [family, vec, fork, stats, error]:
        if not np.isfinite(a).all():
            raise FloatingPointError("Nonfinite path")
    binned = stats.mean(2)
    binned[:, :, 12:18] = stats[:, :, :, 12:18].max(2)
    return binned, error


def prefix(seed, w, step=STEP):
    cut, rng = initial(seed, w)
    family = cut[:, None].repeat(5, axis=1)
    family[:, 1:, 0, :2] += step*MOVES
    vec = np.zeros((2, len(VAR), 2, 3, 8))
    vec[:, 0, :, 0, :2] = step*np.eye(2)
    ev = np.full((2, len(REAL), 4, 6), END+1, np.int32)
    te = np.full((2, len(VAR), 2, 2), END+1, np.int32)
    k = abs(cut[:, 0, :2]).argmax(1)
    stats, error = advance(rng, CUT, PREFIX, k, family, vec, ev, te)
    return dict(cut=cut, family=family, vec=vec[:, 0], ev=ev[:, 0], te=te[:, 0], stats=stats,
                error=error, rng=json.dumps(rng.bit_generator.state))


def forks(family):
    return np.concatenate([np.tile(family[:, 1:], (1, 7, 1, 1)), family], axis=1)


def suffix(p, control=True, alt=None):
    rng = np.random.default_rng(0 if alt is None else int(alt))
    if alt is None:
        rng.bit_generator.state = json.loads(str(p["rng"]))
    family = p["family"].copy()
    k = abs(family[:, 0, 0, :2]).argmax(1)
    vec = p["vec"][:, None].repeat(len(VAR), axis=1)
    ev = p["ev"][:, None].repeat(len(REAL), axis=1)
    te = p["te"][:, None].repeat(len(VAR), axis=1)
    fork = forks(family) if control else None
    stats, error = advance(rng, PREFIX, END, k, family, vec, ev, te, fork)
    final = np.zeros((2, 38, 10))
    final[:, :5] = family[:, :, 0]
    if control:
        final[:, 5:] = fork[:, :, 0]
    else:
        ev[:, 1:] = END+1
    return dict(final=final, event=ev, tangent=te, tail=stats, err=error, controlled=control)


def row(z, i):
    return {k: v[i] for k, v in z.items()}


def stack(rows):
    return {k: np.stack([r[k] for r in rows]) for k in rows[0]}


def merge(paths):
    parts = [dict(np.load(p)) for p in paths]
    return {k: np.concatenate([r[k] for r in parts]) for k in parts[0]}


def check_baseline(seed, w, p, s):
    natural = tiny.train(np.stack([w, w]), int(seed)+3100000, release=RELEASE)
    np.testing.assert_array_equal(natural[CUT], p["cut"][:, 0])
    np.testing.assert_array_equal(natural[PREFIX], p["family"][:, 0, 0])
    np.testing.assert_array_equal(natural[-1], s["final"][:, 0])


def run(stage, z, offset, stop, counts, out, check=False):
    build()
    nflag, nagree = counts
    def task(i):
        start = row(z, i)
        if stage == "prefix":
            return prefix(start["seed"], start["w"])
        ctrl = i < nflag or (start["weak"][0] == start["weak"][1] and i-first_agree < nagree)
        s = suffix(start, ctrl)
        if check:
            check_baseline(start["seed"], start["w"], start, s)
        return s

    first_agree = int(np.count_nonzero(z["weak"][:, 0] != z["weak"][:, 1]))
    with ThreadPoolExecutor(2) as pool:
        for i in range(offset, stop, 32):
            a = time.process_time()
            block = stack(list(pool.map(task, range(i, min(i+32, stop)))))
            file = out/f"{stage}-{i:04}.npz"
            np.savez(file, **block)
            print(file.name, digest(*block.values()), f"CPU {time.process_time()-a:.2f}", flush=True)


def read_blocks(base, stage, n):
    z = merge([base/f"{stage}-{i:04}.npz" for i in range(0, n, 32)])
    assert len(next(iter(z.values()))) == n
    return z


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["design", "prefix", "suffix"])
    parser.add_argument("out", type=Path)
    parser.add_argument("nflag", type=int)
    parser.add_argument("nctrl", type=int)
    parser.add_argument("--controls", type=int, nargs=2, default=(0, 0))
    parser.add_argument("--begin", type=int, default=0)
    parser.add_argument("--stop", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    assert not os.environ.get("CUDA_VISIBLE_DEVICES")
    path = args.out/"starts.npz"
    if args.stage == "design":
        z = panel(args.nflag, args.nctrl)
        print("N", len(z["seed"]), "range", z["seed"].min(), z["seed"].max(), digest(*z.values()))
        np.savez(path, **z)
        return
    z = dict(np.load(path))
    n = len(z["seed"])
    assert n == args.nflag+args.nctrl and args.begin % 32 == 0
    if args.stage == "suffix":
        z.update(read_blocks(args.out, "prefix", n))
    run(args.stage, z, args.begin, args.stop or n, args.controls, args.out, args.check)


if __name__ == "__main__":
    main()
