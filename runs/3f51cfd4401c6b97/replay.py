"""CPU replay of ARC DistRNN, width=length=2. See run.py for the experiment."""
import ctypes as ct
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from az.model import W
from az.zoo import checkpoint

HERE = Path(__file__).resolve().parent
SEEDS = range(260000, 260512)
WARM = 2**14
STEPS = [*range(0, 2049, 64), 4096, 8192, WARM]
LONG = STEPS + [32768, 65536]
ARMS = ('original', 'target', 'sham')
FLAGS = '-O3 -march=native -ffast-math -fopenmp-simd -fPIC -shared'


def build(tmp):
    binary = tmp / 'train.so'
    subprocess.run(['g++', *FLAGS.split(), HERE / 'train.cpp', '-o', binary], check=True)
    lib = ct.CDLL(str(binary.resolve()))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    lib.train.argtypes = [ct.c_int]*3 + [array]*3
    lib.gradient.argtypes = [array]*3
    lib.train.restype = lib.gradient.restype = None
    return lib


def init(seed):
    torch.manual_seed(seed)
    layers = torch.nn.Sequential(torch.nn.RNN(1, 2, bias=False, nonlinearity='relu', batch_first=True),
                                 torch.nn.Linear(2, 2, bias=False))
    return torch.nn.utils.parameters_to_vector(layers.parameters()).detach().double().numpy()


def unpack(w):
    return W(w[:2], w[2:6].reshape(2, 2), w[6:].reshape(2, 2))


def score(w):
    return w[..., :2] - (w[..., 8:]-w[..., 6:8])/2


def predict(b):
    # +1 means strict class 0 only, -1 strict class 1 only, 0 both signs.
    return np.where(b[..., 0]*b[..., 1] > 0, np.sign(b[..., 0]), 0).astype(int)


def arms(w):
    q = predict(score(w))
    if not q:
        return w[None], -1
    a, _, out = unpack(w)
    d = out[1] - out[0]
    # Orthogonal quarter turns in (a, d/sqrt(2)). Their new scores are opposites.
    ar, dr = -d/math.sqrt(2), math.sqrt(2)*a
    br = ar-dr/2
    j = int(np.minimum(abs(br), abs(score(w)[::-1])).argmax())
    assert br[j] != 0
    starts = np.tile(w, (3, 1))
    for row, desired in zip(starts[1:], (-q, q)):
        direction = desired*np.sign(br[j])
        ai, _, oi = unpack(row)
        ai[j] = direction*ar[j]
        oi[:, j] = out[:, j].mean() + np.array([-.5, .5])*direction*dr[j]
    lengths = np.linalg.norm(starts[1:]-w, axis=1)
    np.testing.assert_allclose(lengths[0], lengths[1], atol=1e-14, rtol=0)
    np.testing.assert_allclose(np.linalg.norm(starts, axis=1), np.linalg.norm(w), atol=1e-14, rtol=0)
    np.testing.assert_array_equal(predict(score(starts)), [q, 0, q])
    return starts, j


def closed(w):
    """Signed sufficient condition for zero gradient on half the plane."""
    a = w[..., :2]
    r = w[..., 2:6].reshape(*a.shape, 2)
    silence = ((r @ np.abs(a)[..., None]) <= 0).all(axis=(-2, -1))
    return predict(a)*silence


def batches(data_seed, n):
    rng = np.random.Generator(np.random.PCG64(data_seed))
    for t in range(0, n, 512):
        yield t, rng.standard_normal((min(n-t, 512), 2, 1024))


def train(lib, starts, data_seed, n):
    state = np.zeros((len(starts), 3, 10))
    state[:, 0] = starts
    path = np.empty((n+1, len(starts), 10))
    path[0] = starts
    for t, data in batches(data_seed, n):
        lib.train(t, len(data), len(starts), data, state, path[t+1:t+1+len(data)])
    assert np.isfinite(path).all()
    return path


def replay(lib, starts, data_seed, steps):
    path = train(lib, starts, data_seed, steps[-1])
    gate = closed(path[:WARM+1])
    first = np.where(gate.any(axis=0), (gate != 0).argmax(axis=0), -1)
    stable = np.where(gate[-1] != 0, WARM - (gate[::-1] != gate[-1]).argmax(axis=0) + 1, -1)
    stable[(gate == gate[-1]).all(axis=0) & (gate[-1] != 0)] = 0
    return path[steps].transpose(1, 0, 2), first, stable


def torch_optimizer(params):
    opt = torch.optim.AdamW(params, lr=.04/math.sqrt(2), weight_decay=.001)
    schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: min(1., t/WARM)*max(.01, .01**(2*t/2**20)))
    return opt, schedule


def check_training(lib):
    for s in range(5):
        np.testing.assert_array_equal(init(s), np.concatenate([a.ravel() for a in checkpoint(s, 0, (2, 2))]))
    # Independent backward pass and AdamW using the actual torch recurrence.
    params = torch.nn.RNN(1, 2, nonlinearity='relu', bias=False, batch_first=True).double()
    linear = torch.nn.Linear(2, 2, bias=False).double()
    all_params = [*params.parameters(), *linear.parameters()]
    flatten = torch.nn.utils.parameters_to_vector
    errors = []
    for s in [0, 1, 3]:
        w = init(s)
        torch.nn.utils.vector_to_parameters(torch.from_numpy(w.copy()), all_params)
        opt, schedule = torch_optimizer(all_params)
        data = np.random.Generator(np.random.PCG64(s)).standard_normal((128, 2, 1024))
        path = train(lib, w[None], s, len(data))[:, 0]
        for t, xy in enumerate(data):
            x = torch.from_numpy(xy.T.copy())
            logits = linear(params(x[..., None])[1][0])
            loss = torch.nn.functional.cross_entropy(logits, x.argsort(-1)[:, -2])
            loss.backward()
            g = np.empty(10)
            lib.gradient(flatten(all_params).detach().numpy(), xy, g)
            grad = flatten([p.grad for p in all_params]).numpy()
            opt.step()
            schedule.step()
            opt.zero_grad()
            err = flatten(all_params).detach().numpy()-path[t+1]
            errors.append([abs(g-grad).max(), abs(err).max()])
    worst = np.max(errors, axis=0)
    assert max(worst) < 1e-11, worst
    return f'archive start 5/5 identical, 3x128 torch comparisons max abs gradient={worst[0]:.3g}, weight={worst[1]:.3g}'


def torch_replay(initial, n=WARM):
    """Independent float32 autograd/AdamW check of the first eight paired edits."""
    seeds = [s for s, (x, _) in initial.items() if len(x) == 3][:8]
    rngs = [np.random.Generator(np.random.PCG64(s+1000000)) for s in seeds]
    w = torch.nn.Parameter(torch.tensor(np.concatenate([initial[s][0] for s in seeds]), dtype=torch.float32))
    opt, schedule = torch_optimizer([w])
    for start in range(0, n, 64):
        draws = np.stack([g.standard_normal((min(64, n-start), 2, 1024)) for g in rngs], axis=1)
        for x in torch.from_numpy(draws).float():
            u, v = x.repeat_interleave(3, 0).unbind(1)
            a = w[:, None, :2]
            R, O = (ww.reshape(-1, 2, 2).transpose(1, 2) for ww in (w[:, 2:6], w[:, 6:]))
            h = torch.relu(u[..., None]*a)
            z = torch.relu(torch.bmm(h, R)+v[..., None]*a)
            logits = torch.bmm(z, O).reshape(-1, 2)
            loss = torch.nn.functional.cross_entropy(logits, (v < u).long().ravel(), reduction='sum')/1024
            loss.backward()
            opt.step()
            schedule.step()
            opt.zero_grad()
    return w.detach().double().numpy()
