"""Ordinary ARC training and exact transfer of the three pieces of state."""
from hashlib import sha256
from pathlib import Path
from time import process_time
import os
import sys

import numpy as np
import torch

from az import teachers, zoo

assert os.environ["CUDA_VISIBLE_DEVICES"] == "" and os.environ["OPENBLAS_NUM_THREADS"] == "1"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".cache"
START, DEV = 1840000, 1859000
AGE, SWITCH, FINAL = 4096, 64, 256
RELEASE = AGE + SWITCH
R = np.arange(16, 272)
SIZES = (16, 256, 160)
MOMENTS = ("exp_avg", "exp_avg_sq")
STOPS = np.array([*range(17), 24, 32, 48, 64, 96, 128, 192, 256])
AT = {int(t): j for j, t in enumerate(STOPS)}


def rates(age, n):
    return np.array([.01*(min(1., t/16384)*max(.01, .01**(2*t/2**20))) for t in range(age, age+n)])


PRE = rates(AGE, SWITCH)
POST = rates(RELEASE, FINAL)


def log(*args):
    print(f"{process_time():.3f}s", *args, flush=True)


def file(kind, seed):
    return CACHE / f"{kind}{seed}.npz"


def read(kind, seed):
    with np.load(file(kind, seed)) as archive:
        return dict(archive)


def digest(data):
    h = sha256()
    for k, a in sorted(data.items()):
        a = np.ascontiguousarray(a)
        h.update(f"{k} {a.dtype} {a.shape}".encode())
        h.update(a)
    return h.hexdigest()


def write(kind, seed, **data):
    assert all(np.isfinite(a).all() for a in data.values())
    path = file(kind, seed)
    tmp = path.with_suffix(".new.npz")
    np.savez(tmp, **data)
    tmp.replace(path)
    log(kind, seed, digest(data))


def rng(seed):
    return torch.Generator().manual_seed(int(seed))


def stream_seed(seed, offset):
    value = int(seed)+(offset if seed < DEV else offset//100)
    assert START <= value <= 1859999
    return value


def batch(stream):
    x = torch.randn(1024, 10, generator=stream)
    return x, teachers.batch(x)


def prefix(seed, age=AGE):
    state = zoo.training(zoo.initialize(int(seed)))
    stream = rng(stream_seed(seed, 1000))
    for _ in range(age):
        x = torch.randn(1024, 10, generator=stream)
        zoo.update(state, x, x.sort(dim=1, stable=True).indices[:, -2])
    return state, stream


def params(state):
    return list(state[0].parameters())


def views(state):
    return [p.detach().numpy().reshape(-1) for p in params(state)]


def pack(state):
    return zoo.snapshot(state).astype(np.float32)


def install(state, snap):
    for p, values in zip(params(state), torch.from_numpy(snap).split(SIZES, 1)):
        p.detach().copy_(values[0].view_as(p))
        for k, value in zip(MOMENTS, values[1:]):
            state[1].state[p][k].copy_(value.view_as(p))


def restore(seed, snap, age):
    state = zoo.training(zoo.initialize(int(seed)))
    _, opt, sched = state
    for p in params(state):
        p.grad = torch.zeros_like(p)
    opt.step()
    sched.step()
    for p in params(state):
        opt.state[p]["step"].fill_(age)
    sched.last_epoch = age-1
    sched.step()
    install(state, snap)
    assert opt.param_groups[0]["lr"] == rates(age, 1)[0]
    np.testing.assert_array_equal(pack(state), snap)
    return state


def save_fork(seed):
    state, stream = prefix(seed)
    write("fork", seed, fork=pack(state), stream=stream.get_state().numpy())


def smoke():
    import scipy
    log("versions", np.__version__, scipy.__version__, torch.__version__,
        "threads", torch.get_num_threads(), torch.get_num_interop_threads())
    a, stream = prefix(DEV, 8)
    b = restore(DEV, pack(a), 8)
    x, y = batch(stream)
    gold = teachers.labels(x.double().numpy())
    for k in "NZ":
        np.testing.assert_array_equal(y[k].numpy(), gold[k])
    for state in (a, b):
        zoo.update(state, x, y["Z"])
    np.testing.assert_array_equal(pack(a), pack(b))
    log("labels and native state restoration OK", digest({"test":pack(b)}))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        smoke()
    else:
        for i in range(*map(int, sys.argv[1:])):
            save_fork(i)
