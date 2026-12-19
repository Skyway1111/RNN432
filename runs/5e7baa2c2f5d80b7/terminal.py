"""Forecasts through warmup. Check agreement at the previously frozen +4096 cut."""
import ctypes as ct
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import tempfile
import time

import numpy as np

from experiment import FLAGS, HERE, LR, digest, edit
from resolve import lookup

ARMS = [0, 3, 16, 17, 10, 11]


def run(meta, states, resolved, mode=0, arms=ARMS):
    with tempfile.TemporaryDirectory() as tmp:
        so = tmp+"/terminal.so"
        flags = [f"-DREFINE={mode}"] if mode else []
        subprocess.run(["g++", *FLAGS.split(), *flags, HERE/"terminal.cpp", "-o", so], check=True)
        lib = ct.CDLL(so)
    array = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    index = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    lib.horizon.argtypes = [ct.c_int, index, index, array, array, array, index, array]
    lib.horizon.restype = None
    table = lookup()
    t = np.arange(1, 16385)
    rates = np.column_stack([1-.001*LR[:16384], LR[:16384]/(1-.9**t), 1/np.sqrt(1-.999**t)])
    work = np.stack([edit(row, cut)[arms] for row, cut in zip(meta, states)])
    times = np.repeat(meta[:, 1], len(arms)).astype(np.int32).reshape(len(meta), -1)
    who = np.repeat(meta[:, 2], len(arms)).astype(np.int32).reshape(len(meta), -1)
    events = np.zeros((*times.shape, 4), np.int32)
    early = np.empty((*times.shape, 2))

    def block(lo):
        ix = slice(lo, lo+16)
        lib.horizon(times[ix].size, times[ix], who[ix], rates, table, work[ix], events[ix], early[ix])

    tic = time.process_time()
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(block, range(0, len(meta), 16)))
    if not mode:
        np.testing.assert_array_equal(resolved[1][:, [0, 3], -1], early[:, :2])
    assert np.isfinite(work).all()
    w = work[:, :, 0].copy()
    print("warm forecast N", len(meta), "refinement mode", mode, "final and events digest",
          digest(w, events), f"CPU {time.process_time()-tic:.3f} s")
    print("Predicted bilateral counts by signs", arms, (w[..., 0]*w[..., 1] < 0).sum(0))
    return w, events


if __name__ == "__main__":
    z = np.load(sys.argv[1])
    w, events = run(z["meta"], z["state"], np.load(sys.argv[2])["resolved"])
    np.savez(sys.argv[3], horizon=w, crossings=events)
