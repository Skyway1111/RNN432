"""Supplement: resolve every update and account for per-example gradient variability."""
import argparse
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.special import expit

from experiment import FLAGS, HERE, LR, digest, edit
from field import angles, nodes


def build(refine=False):
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/"resolve.so"
        flags = ["-DREFINE=1"] if refine else []
        subprocess.run(["g++", *FLAGS.split(), *flags, HERE/"resolve.cpp", "-o", so], check=True)
        lib = ct.CDLL(str(so))
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    idx = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.field.argtypes = [array]*4
    lib.integrate.argtypes = [ct.c_int, ct.c_int, idx]+[array]*4
    lib.field.restype = lib.integrate.restype = None
    return lib


def lookup():
    x, weights = nodes(128)
    r = 6*(x+1)
    prob = 6*weights*r*np.exp(-r*r/2)
    u = np.arange(-4095, 4096)/4096
    logit = u/(1-abs(u))
    first = r*expit(logit[:, None]*r)
    return np.vstack([[0., 0.], np.column_stack([first@prob, (first*first)@prob]), [np.sqrt(np.pi/2), 2.]])


def reference(w, n):
    """Independent direct quadrature, including both observations in each sequence."""
    a = w[:2]
    R = w[2:6].reshape(2, 2)
    d = w[8:]-w[6:8]
    points, weights = nodes(96)
    rho = 6*(points+1)
    radial = 6*weights*rho*np.exp(-rho*rho/2)/(2*np.pi)
    raw = np.zeros((2, 10))
    for s in (-1, 1):
        c = R@np.maximum(s*a, 0)
        phi, prob = angles([-np.pi/2, s*np.pi/4, np.pi/2, *np.arctan(-c/a)], n)
        x, y = s*np.cos(phi), np.sin(phi)
        h = np.maximum(x[:, None]*a, 0)
        z = np.maximum(y[:, None]*a+h@R.T, 0)
        pred = expit((z@d)[:, None]*rho)
        delta = (pred-(y < x)[:, None])*rho
        out = (z > 0)*d
        gw = y[:, None]*out+x[:, None]*(out@R)*(h > 0)
        gr = (out[:, :, None]*h[:, None]).reshape(-1, 4)
        slopes = np.column_stack([gw, gr, -z, z])
        for i in (1, 2):
            raw[i-1] += ((delta**i@radial)*prob)@(slopes**i)
    return raw


def check(lib, table, initial):
    errors = []
    for w in initial[:8, ::3, 0].reshape(-1, 10):
        w = np.ascontiguousarray(w)
        for v in (w, w*np.r_[-1., np.ones(9)]):
            out = np.empty((2, 10))
            lib.field(v, table, out[0], out[1])
            errors.append([np.max(abs(reference(v, n)-out), 1) for n in (4, 32)])
            assert (out[0]**2 <= out[1]+1e-12).all()
    peak = np.max(errors, axis=0)
    print("max errors mean, raw second moment vs uncached 4/32-node reference", peak)
    assert peak[0].max() < 5e-5


def run(meta, states):
    initial = np.stack([edit(row, state)[:8] for row, state in zip(meta, states)])
    lib, table = build(), lookup()
    stop = int(meta[:, 1].max())+4096
    t = np.arange(1, stop+1)
    lr = LR[:stop]
    rates = np.column_stack([1-.001*lr, lr/(1-.9**t), 1/np.sqrt(1-.999**t)])
    check(lib, table, initial)
    tic = time.process_time()
    times = np.repeat(meta[:, 1], 8).astype(np.int32)

    def variant(noise):
        work = initial.copy()
        path = np.empty((len(work), 8, 5, 2))
        lib.integrate(len(times), noise, times, rates, table, work, path)
        assert np.isfinite(path).all() and (path != 0).all()
        return path

    with ThreadPoolExecutor(2) as pool:
        resolved = np.stack(list(pool.map(variant, [0, 1])))
    pred = np.sign(resolved).mean(-1)
    print("N", len(meta), "resolved weights sha256", digest(resolved))
    print("L,H predicted changes, rows deterministic / +variance; +1 +16 +256 +1536 +4096")
    print((pred[:, :, 0] != pred[:, :, 3]).sum(1))
    print(f"resolve compute CPU {time.process_time()-tic:.3f} s")
    return resolved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    z = np.load(args.file)
    np.savez(args.out, resolved=run(z["meta"], z["state"]), meta=z["meta"])
