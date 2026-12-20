"""Shared recipe, prefix traversal and independent controls for teaching-search."""
import ctypes as c
import itertools
from pathlib import Path
from time import process_time

import numpy as np

ROOT = Path(__file__).resolve().parent
K, L, B, H = 6, 256, 16, 4096
Y, SPAN, STRIDE = .90, 32, 16
ORDERS = np.array(list(itertools.permutations(range(K))), np.int32)
F = np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS")
I = np.ctypeslib.ndpointer(np.int32, flags="C_CONTIGUOUS")
lib = c.CDLL(str(ROOT/"sweep.so"))
lib.sweep.argtypes = [c.c_int]*8 + [c.c_double, F, F, c.c_int, I, F, F, F, c.c_void_p]
lib.sweep.restype = c.c_long
lib.continue_from.argtypes = [c.c_int]*5 + [c.c_double, F, F, F, F]
lib.continue_from.restype = None
lib.scores.argtypes = [F, c.c_int, F]
lib.scores.restype = None


def start(seed):
    from az.tiny import initial
    s = np.zeros((3, 10))
    s[0] = initial(seed)
    return s


def pool(seed, k=K, length=L, batch=B, horizon=H):
    assert batch % 2 == 0 and horizon >= k*length
    rng = np.random.default_rng([seed, 1])
    radius = np.sqrt(-2*np.log1p(-rng.random((length, batch//2))))
    jitter = rng.random(radius.shape)
    theta = np.pi/4 + (np.arange(k)[:, None, None]+jitter)*np.pi/k
    positive = radius[..., None]*np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    data = np.empty((horizon, batch, 2))
    data[:k*length] = np.concatenate([positive, -positive], axis=2).reshape(-1, batch, 2)
    data[k*length:] = np.random.default_rng([seed, 2]).standard_normal((horizon-k*length, batch, 2))
    return data


def reps(k=K, pairs=6):
    # Equal-probability midpoints on half the circle and their antipodes, mean radius.
    bins = np.arange(k+1)[:, None]
    quantiles = (np.arange(pairs)+.5)/pairs
    theta = np.pi/4 + np.pi*np.where(bins==k, quantiles, (bins+quantiles)/k)
    positive = np.sqrt(np.pi/2)*np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    return np.concatenate([positive, -positive], axis=1)


def run(state, data, orders=ORDERS, mode=0, stride=STRIDE, length=L, horizon=H,
        span=SPAN, target=Y, trace=False):
    n, k = orders.shape
    blocks = len(data)-1 if mode else k+(len(data)-horizon)//length
    assert len(data) == (blocks+1 if mode else horizon+(blocks-k)*length)
    assert not trace or n==1
    assert state.shape == (3, 10) and data.shape[2]==2 and orders.min()>=0 and orders.max()<blocks
    out = np.empty((n, 2, 12))
    release = np.empty((n, 3, 10))
    terminal = np.empty_like(release)
    path = None
    if trace:
        path = np.full((horizon+1, 11), np.nan)
        path[0, :10] = state[0]
        path[0, 10] = score(state[:1])[0, 0]
    begin = process_time()
    work = lib.sweep(blocks, k, length, horizon, data.shape[1], stride if mode else 1, mode, span, target,
                     data, state, n, np.ascontiguousarray(orders), out, release, terminal,
                     None if path is None else path.ctypes.data)
    return out, release, terminal, path, work, process_time()-begin


def score(weights):
    out = np.empty((len(weights), 2))
    lib.scores(np.ascontiguousarray(weights), len(weights), out)
    return out


def suffix(starts, data, t=K*L, span=SPAN, target=Y):
    end = np.empty_like(starts)
    out = np.empty((len(starts), 12))
    lib.continue_from(t, t+len(data), data.shape[1], len(starts), span, target, data, starts, out, end)
    return out, end


def select(pred, horizon=H):
    hit, peak = pred[:, 1], pred[:, 2]
    fast = np.lexsort((-peak, hit))[0]
    slow = np.lexsort((peak, -hit))[0]
    late = np.lexsort((peak, np.where(hit>horizon, 1, -hit)))[0]
    return np.array([fast, slow, late])


def order_string(idx):
    return ''.join(map(str, ORDERS[idx]))
