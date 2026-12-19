"""Prospective one-sided sign-approach screen and matched training forks."""
import argparse
import ctypes as ct
import hashlib
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from az import tiny
from recount import side

HERE = Path(__file__).resolve().parent
OFFSET = 3100000
GRID = np.arange(.25, 4, .5)
ARMS = tuple(map(str, GRID)) + tuple("C U V- V+ IL IH GL GH ZL ZH JL JH SL SH".split())
PAIR = [0, 3]
N = len(ARMS)
FLAGS = "-O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared"
CLOCK = np.arange(2**20, dtype=float)
LR = .04/np.sqrt(2)*np.minimum(CLOCK/16384, 1)*np.maximum(.01**(2*CLOCK/2**20), .01)
PREFIX = 2048


def kernel():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/"fork.so"
        subprocess.run(["g++", *FLAGS.split(), HERE/"fork.cpp", "-o", so], check=True)
        lib = ct.CDLL(str(so))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.train.argtypes = [ct.c_int]*3+[array]*3
    lib.controlled.argtypes = lib.train.argtypes
    lib.approach.argtypes = [ct.c_int]*2+[array]*2+[ct.POINTER(ct.c_int)]
    lib.gradient.argtypes = [array]*3
    lib.train.restype = lib.gradient.restype = None
    lib.controlled.restype = ct.c_double
    lib.approach.restype = ct.c_int
    return lib


def digest(*args):
    h = hashlib.sha256()
    for x in args:
        h.update(np.ascontiguousarray(x))
    return h.hexdigest()


def batch(rng, n):
    return rng.standard_normal((n, 2, 1024))


def suffix(seed, t, alt):
    rng = np.random.default_rng(seed+OFFSET+int(alt)*1000000)
    for i in range(0, t, 512):
        batch(rng, min(512, t-i))
    return rng


def screen(lib, start, seed):
    rng = np.random.default_rng(seed+OFFSET)
    state = np.zeros((3, 10))
    state[0] = start
    who = ct.c_int()
    flags = 0
    t = 0
    while t < PREFIX:
        x = batch(rng, 256)
        lo = t
        while t < lo+256:
            t = lib.approach(t, lo+256-t, x[t-lo:], state, ct.byref(who))
            j = who.value
            if j < 0:
                break
            p = int(np.sign(state[0, 0]))
            y = side(state[0])
            flags |= {p: 1, 0: 2, -p: 4, 2: 8}[y]
            if y == p:
                return (seed, t, j, p, flags), state
    assert np.isfinite(state).all()
    return (seed, 0, -1, 0, flags), None


def edit(meta, state):
    _, t, j, p, _ = meta
    w, m, v = state
    a, b = p*w[[j, 1-j]]
    assert 0 < a <= b and p == side(w) and 1 <= t <= PREFIX
    speed = p*m[j]/(1-.9**t)/(np.sqrt(v[j]/(1-.999**t))+1e-8)
    assert a <= LR[t]*speed
    arms = np.repeat(state[None], N, 0)
    r, u = 2+3*j, 3+j
    v, d = 4-j, 5-3*j
    arms[:9, 0, r] = np.r_[GRID, 1.]
    arms[:9, 0, u] -= (arms[:9, 0, r]-w[r])*a/b
    arms[10:12] = arms[8]
    arms[10:12, 0, v] += [-.75, .75]
    arms[10:12, 0, d] -= np.array([-.75, .75])*a/b
    arms[12:14] = arms[16:18] = arms[18:20] = arms[PAIR]
    arms[14:16] = arms[20:22] = arms[8]
    arms[16:18, 1:] = 0
    return arms


def gradient(lib, w, xy):
    g = np.empty(10)
    lib.gradient(w, xy, g)
    return g


def advance(lib, t, data, arms, controls=False):
    out = np.empty((len(data), len(arms), 10))
    assert data.shape == (len(data), 2, 1024) and arms.shape == (len(arms), 3, 10)
    if controls:
        assert len(arms) == N and len(data) == 256 and t+len(data) <= tiny.WARMUP
        err = lib.controlled(t, len(data), len(arms), data, arms, out)
        assert err < 2e-13, err
    else:
        lib.train(t, len(data), len(arms), data, arms, out)
        err = 0.
    assert np.isfinite(out).all()
    return out, err


def fork(lib, meta, state, alt=False, until=tiny.WARMUP):
    seed, cut, j, p, _ = meta
    rng = suffix(seed, cut, alt)
    arms = edit(meta, state)
    x = batch(rng, 256)
    w0 = arms[:, 0].copy()
    path, err = advance(lib, cut, x, arms, controls=True)
    # Raw batch gradients before, reflected (diagnostic), and after one real step.
    q = (p*x[0] < 0).all(0)
    reflected = w0[PAIR].copy()
    reflected[:, j] *= -1
    pre = np.stack([gradient(lib, w, x[0]) for w in w0[:12]])
    probe = np.array([[p*gradient(lib, w, data)[j] for data in (x[0]*q, x[0])] for w in reflected])
    after = np.array([p*gradient(lib, w, x[1])[j] for w in path[0]])
    early = path[[0, 15, 255]]
    # For each arm record first exit, first return, last sign change, total transitions.
    summary = np.zeros((N, 4), dtype=np.int32)
    prev = np.zeros(N, dtype=bool)

    def changes(traj, start):
        flipped = p*traj[:, :, j] < 0
        changed = np.diff(flipped, axis=0, prepend=prev[None])
        count = changed.sum(0)
        if count.any():
            for k in np.flatnonzero(count):
                times = np.flatnonzero(changed[:, k])+start+1
                seen = summary[k, 3]
                take = max(0, min(2-seen, len(times)))
                summary[k, seen:seen+take] = times[:take]
                summary[k, 2] = times[-1]
                summary[k, 3] += count[k]
        prev[:] = flipped[-1]

    changes(path, 0)
    for t in range(cut+256, until, 512):
        path, _ = advance(lib, t, batch(rng, min(512, until-t)), arms)
        changes(path, t-cut)
    return dict(final=arms[:, 0].copy(), early=early, events=summary, pre=pre, batch_probe=probe,
                after=after, norm_err=err, post=arms[:, 1:].copy())


def stack(rows):
    return {k: np.stack([x[k] for x in rows]) for k in rows[0]}


def run_screen(lib, seeds, limit):
    found, log = [], []
    with ThreadPoolExecutor(2) as pool:
        for i in range(0, len(seeds), 32):
            ss = seeds[i:i+32]
            init = [tiny.initial(int(s)) for s in ss]
            for meta, state in pool.map(lambda pair: screen(lib, *pair), zip(init, ss)):
                log.append(meta)
                if state is not None:
                    found.append(state)
                    if len(found) == limit:
                        break
            if len(found) == limit:
                break
    log = np.asarray(log, dtype=np.int32)
    return dict(log=log, meta=log[log[:, 1] > 0], state=np.array(found).reshape(-1, 3, 10))


def run_forks(lib, meta, states, alt, until=tiny.WARMUP):
    if not len(meta):
        raise ValueError("No eligible starts in this block")
    with ThreadPoolExecutor(2) as pool:
        return stack(list(pool.map(lambda row: fork(lib, *row, alt, until), zip(meta, states))))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["screen", "train", "repeat", "alt"])
    parser.add_argument("file", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    lib = kernel()
    tic = time.process_time()
    if args.action == "screen":
        rows = run_screen(lib, range(args.start, args.end), args.limit)
        print("Screen", len(rows["log"]), "through", rows["log"][-1, 0],
              "eligible", len(rows["meta"]), "digest", digest(rows["log"], rows["state"]))
    else:
        z = np.load(args.file)
        sl = slice(args.start, args.end)
        meta, state = z["meta"][sl], z["state"][sl]
        rows = run_forks(lib, meta, state, args.action == "alt")
        print(args.action, args.start, args.end, "N", len(meta), "max norm error", rows["norm_err"].max(),
              "digest", digest(rows["final"], rows["early"], rows["events"]))
        rows["meta"] = meta
    print(f"compute CPU {time.process_time()-tic:.3f} s")
    np.savez(args.dest or args.file, **rows)


if __name__ == "__main__":
    main()
