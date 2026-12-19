"""Design, training and event forks. ARC replay adapted from tiny-basins, 1c25ac7."""
import ctypes as ct
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from az.model import W

HERE = Path(__file__).resolve().parent
FLAGS = '-O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared'
SEEDS = range(831000, 832024)
WARM = 2**14
STEPS = [0, 256, 512, 768, 1024, 1536, 2048, 4096, 8192, WARM]
FULL = STEPS + [2**i for i in range(15, 21)]
ONE = np.ones(10)
NAMES = 'U B S DB DS RB RS EB ES LB LS NB NS plus minus'.split()


def build(tmp):
    tmp.mkdir(exist_ok=True)
    binary = tmp / 'train.so'
    subprocess.run(['g++', *FLAGS.split(), HERE / 'train.cpp', '-o', binary], check=True)
    lib = ct.CDLL(str(binary.resolve()))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    lib.train.argtypes = [ct.c_int]*3 + [array]*4 + [ct.c_int]*2
    lib.project.argtypes = [ct.c_int]*3 + [array]*4
    lib.masked.argtypes = [array, ct.c_int, array, array]
    lib.gradient.argtypes = [array]*3
    lib.train.restype = lib.project.restype = lib.gradient.restype = lib.masked.restype = None
    return lib


def init(seed):
    torch.manual_seed(seed)
    layers = torch.nn.Sequential(torch.nn.RNN(1, 2, bias=False, nonlinearity='relu', batch_first=True),
                                 torch.nn.Linear(2, 2, bias=False))
    return torch.nn.utils.parameters_to_vector(layers.parameters()).detach().double().numpy()


def unpack(w):
    return W(w[:2], w[2:6].reshape(2, 2), w[6:].reshape(2, 2))


def read(w):
    return w[..., 8:] - w[..., 6:8]


def score(w):
    return w[..., :2] - read(w)/2


def predict(b):
    return np.where(b[..., 0]*b[..., 1] > 0, np.sign(b[..., 0]), 0).astype(int)


def closed(w):
    a = w[..., :2]
    r = w[..., 2:6].reshape(*a.shape, 2)
    return predict(a)*((r @ np.abs(a)[..., None]) <= 0).all(axis=(-2, -1))


def scale(j, c):
    d = np.ones(2)
    d[j] = c
    return np.r_[d, (d[:, None]/d).ravel(), 1/d, 1/d]


def center(w, j):
    h = scale(j, 2)
    return (np.sum(w[h < 1]**2)/np.sum(w[h > 1]**2))**.25


def design(w):
    a, d = w[:2], read(w)
    hi, lo = 2*a-d/4, a/2-d
    ok = (hi*lo < 0) & (score(w)[::-1] != 0)
    j = int(np.argmax(np.where(ok, np.minimum(abs(hi), abs(lo)), -1.)))
    arms = {'U': (w, ONE, ONE)}
    if not ok.any():
        for name, c in [('plus', 2.), ('minus', .5)]:
            arms[name] = (w*scale(j, c), ONE, ONE)
        return j, 0, arms
    c = 2. if hi[j]*score(w)[1-j] < 0 else .5
    c0 = center(w, j)
    mid = w*scale(j, c0)
    norm_pair = (.5 <= c0 <= 2 and predict(score(mid*scale(j, c))) == 0
                 and predict(score(mid*scale(j, 1/c))) == np.sign(score(w)[1-j])
                 and score(mid*scale(j, c))[j] != 0)
    for arm, f in [('B', c), ('S', 1/c)]:
        h = scale(j, f)
        direct, recurrent = h.copy(), h.copy()
        direct[2:6] = 1.
        recurrent[:2] = recurrent[6:] = 1.
        arms[arm] = (w*h, ONE, ONE)
        arms['D'+arm] = (w, direct, direct)
        arms['R'+arm] = (w, recurrent, recurrent)
        arms['E'+arm] = (w, direct, ONE)
        arms['L'+arm] = (w, ONE, direct)
        if norm_pair:
            arms['N'+arm] = (mid*h, ONE, ONE)
    assert predict(score(arms['B'][0])) == 0
    assert predict(score(arms['S'][0])) == np.sign(score(w)[1-j])
    return j, int(ok.sum()), arms


def advance(lib, t, data, state, h=None, edit=-1, sign=0):
    if h is None:
        h = np.ones_like(state[:, 0], order='C')
    assert state.shape == (len(h), 3, 10) and h.shape == (len(state), 10)
    assert data.shape == (len(data), 2, 1024)
    assert edit == -1 or (edit in (0, 1) and abs(sign) == 1 and len(state) == 3)
    out = np.empty((len(data), len(state), 10))
    lib.train(t, len(data), len(state), data, state, out, h, edit, sign)
    assert np.isfinite(out).all()
    return out


def start(weights):
    state = np.zeros((len(weights), 3, 10))
    state[:, 0] = weights
    return state


def trajectories(lib, data_seed, specs, steps, project=None):
    weights, early, late = map(np.stack, zip(*specs))
    state = start(weights)
    rng = np.random.Generator(np.random.PCG64(data_seed))
    dense = np.empty((2561, *weights.shape))
    dense[0] = weights
    snapshots = [weights]
    for t in range(0, steps[-1], 512):
        data = rng.standard_normal((512, 2, 1024))
        if project is not None and t < 1024:
            assert len(state) == 4 and project in (0, 1)
            path = np.empty((512, 4, 10))
            lib.project(t, len(data), int(project), data, state, path, early)
            assert np.isfinite(path).all()
        else:
            path = advance(lib, t, data, state, early if t < 1024 else late)
        if t < 2560:
            dense[t+1:t+513] = path
        while len(snapshots) < len(steps) and steps[len(snapshots)] <= t+512:
            snapshots.append(path[steps[len(snapshots)]-1-t].copy())
    return np.stack(snapshots, 1), dense


def crossing_times(path, j):
    def first(x):
        crossed = x[1:]*x[0] <= 0
        return np.where(crossed.any(0), crossed.argmax(0)+1, -1)
    return np.stack((first(path[:2049, :, j]), first(read(path[:2049])[..., j])), 1)


def limit(w, j, p):
    """Population p*dL/da_j on Q in the limit p*a_j -> 0-, holding other weights fixed."""
    r = w[2+3*j]
    def F(t):
        return -math.cos(t) + r*math.sin(t)
    lo = math.atan(max(0., -r))
    slope = 2*F(max(lo, math.pi/4)) - F(lo) - F(math.pi/2)
    return -p*read(w)[j]*slope/(4*math.sqrt(2*math.pi))


def gradient(lib, w, xy):
    g = np.empty(10)
    lib.gradient(w, xy, g)
    return g


def fork(lib, data_seed, path, j):
    a, b = path[:2049, j], path[:2049, 1-j]
    hit = np.flatnonzero((a[:-1]*b[:-1] > 0) & (a[1:]*a[:-1] < 0) & (b[1:]*b[:-1] > 0))
    if not len(hit):
        return None
    t = int(hit[0]+1)
    p = int(np.sign(a[t-1]))
    rng = np.random.Generator(np.random.PCG64(data_seed))
    data = rng.standard_normal((t+256, 2, 1024))
    state = start(path[:1])
    advance(lib, 0, data[:t], state)
    return at_event(lib, path, j, t, p, state, data[t:])


def at_event(lib, path, j, t, p, state, data):
    a = path[:, j]
    np.testing.assert_array_equal(state[0, 0], path[t])
    w, m, v = state[0]
    x = data[0]
    no_q, no_other = np.empty_like(x), np.empty_like(x)
    lib.masked(x, p, no_q, no_other)
    q = (p*x < 0).all(0)
    np.testing.assert_array_equal(no_q, x*~q)
    assert np.sum((no_other == 0).all(0)) == q.sum()
    np.testing.assert_array_equal(no_other[:, q], x[:, q])
    total, keep, control = (p*gradient(lib, w, d)[j] for d in (x, no_q, no_other))
    cut = np.repeat(state, 3, axis=0)
    branch = advance(lib, t, data, cut, edit=j, sign=p)
    np.testing.assert_array_equal(branch[:, 0], path[t+1:t+257])
    return [t, p, closed(path[t-1]), p*a[t], p*read(w)[j], w[2+3*j],
            p*m[j], v[j], limit(w, j, p), q.sum(), total-keep, total-control, total,
            *(p*branch[0, :, j]), *(p*branch[-1, :, j])]


def replay(lib, seed, design_row, mode):
    j, count, arms = design_row
    if mode in ('batch', 'long'):
        arms = {name: arms[name] for name in ('B', 'S')}
    names = [name for name in NAMES if name in arms]
    data_seed = seed + (2700000 if mode == 'batch' else 1700000)
    steps = FULL if mode in ('long', 'outlier') else STEPS
    path, dense = trajectories(lib, data_seed, [arms[n] for n in names], steps)
    times = crossing_times(dense, j)
    meta, events = [], []
    for i, name in enumerate(names):
        idx = NAMES.index(name)
        meta.append([seed, data_seed, j, count, idx, *times[i]])
        if mode in ('base', 'repeat') and name in ('B', 'S'):
            event = fork(lib, data_seed, dense[:, i], j)
            if event:
                events.append([seed, idx, j, *event])
    return np.asarray(meta), path, np.asarray(events).reshape(-1, 22)
