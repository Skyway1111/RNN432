"""Supplementary gradient-only interventions on starts chosen by forecasts."""
import argparse
import ctypes as ct
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from az import tiny
from experiment import FLAGS, HERE, PAIR, LR, advance, batch, digest, edit, suffix

PULSE = 1536
TAGS = ("all", "j", "quadrant", "complement", "all-but-j", "other+", "other-")


def build():
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/"transfer.so"
        subprocess.run(["g++", *FLAGS.split(), HERE/"transfer.cpp", "-o", so], check=True)
        lib = ct.CDLL(str(so))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    lib.transfer.argtypes = [ct.c_int]*4+[array]*4
    lib.train.argtypes = [ct.c_int]*3+[array]*3
    lib.transfer.restype = lib.train.restype = None
    return lib


def initial(meta, state):
    arms = edit(meta, state)
    work = np.repeat(arms[8:9], 14, 0)
    work[:2] = arms[PAIR]
    delta = work[:2, 0]-work[2, 0]
    return work, delta


def train(lib, meta, state):
    seed, t, j, p, _ = meta
    work, delta = initial(meta, state)
    rng = suffix(seed, t, False)
    out = np.empty((256, 14, 10))
    for i in range(t, t+PULSE, 256):
        lib.transfer(i, 256, j, p, batch(rng, 256), delta, work, out)
        assert np.isfinite(out).all()
    exit_w = work[:, 0].copy()
    work[:2, 0] -= delta
    np.testing.assert_allclose(work[:, 0], out[-1], atol=1e-13, rtol=0)
    for i in range(t+PULSE, tiny.WARMUP, 512):
        advance(lib, i, batch(rng, min(tiny.WARMUP-i, 512)), work)
    return work[:, 0].copy(), exit_w, delta


def gradients(w, xy, p):
    param = torch.tensor(w, requires_grad=True)
    x, y = torch.from_numpy(xy)
    a, R, O = param[:, :2], param[:, 2:6].reshape(-1, 2, 2), param[:, 6:].reshape(-1, 2, 2)
    h = torch.relu(a[:, :, None]*x)
    z = torch.relu(R@h+a[:, :, None]*y)
    logits = (O@z).transpose(1, 2).reshape(-1, 2)
    ce = torch.nn.functional.cross_entropy(logits, (y < x).long().repeat(len(w)),
                                           reduction="none").reshape(len(w), -1)/1024
    quad = torch.autograd.grad(ce[:, (p*x < 0) & (p*y < 0)].sum(), param, retain_graph=True)[0]
    total = torch.autograd.grad(ce.sum(), param)[0]
    return total.numpy(), quad.numpy()


def check(lib, meta, cut):
    seed, t, j, p, _ = meta
    work, delta = initial(meta, cut)
    x = batch(suffix(seed, t, False), 64)
    path = np.empty((len(x), 14, 10))
    lib.transfer(t, len(x), j, p, x, delta.copy(), work.copy(), path)
    w, m, v = work.transpose(1, 0, 2).copy()
    w[:2] -= delta
    err = 0.
    for i, xy in enumerate(x):
        (g, alt), (q, aq) = map(lambda a: np.split(a, 2), gradients(np.vstack([w, w+np.tile(delta, (7, 1))]), xy, p))
        diff = alt[:, j]-g[:, j]
        dg = aq[:, j]-q[:, j]
        g[:2] = alt[:2]
        g[2:4, j] = alt[2:4, j]
        g[4:6, j] += dg[4:6]
        g[6:8, j] += (diff-dg)[6:8]
        alt[8:10, j] = g[8:10, j]
        g[8:10] = alt[8:10]
        g[10:12, 1-j] += diff[10:12]
        g[12:14, 1-j] -= diff[12:14]
        m = .9*m+.1*g
        v = .999*v+.001*g*g
        eta = LR[t+i]
        delta *= 1-.001*eta
        u = (m/(1-.9**(t+i+1)))/(np.sqrt(v/(1-.999**(t+i+1)))+1.e-8)
        w = w*(1-.001*eta)-eta*u
        err = max(err, np.max(abs(w-path[i])))
    assert err < 1.e-9, err
    return err


def candidates(z):
    forecast = z["pred"][0]
    return np.flatnonzero(forecast[:, 0] != forecast[:, 3])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("start", type=int)
    parser.add_argument("end", type=int)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    lib = build()
    z = np.load(args.source)
    ix = candidates(z)[args.start:args.end]
    cases = list(zip(z["meta"][ix], z["state"][ix]))
    if args.check:
        print("Transfer 14 arms 64 steps vs torch max abs", max(check(lib, *row) for row in cases[:2]))
    tic = time.process_time()
    with ThreadPoolExecutor(2) as pool:
        warm, stop, offset = map(np.stack, zip(*pool.map(lambda row: train(lib, *row), cases)))
    print("transfer N", len(ix), "SHA256", digest(ix, warm, stop, offset), f"CPU {time.process_time()-tic:.3f} s")
    np.savez(args.dest, ix=ix, warm=warm, stop=stop, offset=offset)


if __name__ == "__main__":
    main()
