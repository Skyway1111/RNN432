"""Secondary replication on new perturbations with NumPy PCG64 reference inputs."""

import sys
from time import process_time

import area
import numpy as np
from study import LEVELS, NH, OFFSET, REF, read, save

import data

METHODS = ("area", "center", "gap", "rank")


def copies(b):
    z = np.random.default_rng(OFFSET + 6000 + b).standard_normal((NH, 432))
    return data.bases()[b] + data.SIGMAS[:, None, None] * z


def predict(b):
    ws = copies(b)
    t = process_time()
    pred = []
    for n in LEVELS:
        cap = n * area.LEVEL
        a, _, _ = area.solve(ws, area.geometry(n), cap)
        c, _, _ = area.solve(ws, area.geometry(n), cap, 4)
        y, w = data.controls(ws, cap)
        pred.append(
            np.concatenate([np.stack((a[..., :2], c[..., :2]), -2), np.stack([y, w], -1)], -2)
        )
    p = np.stack(pred, 2)
    save(
        f"repeat{b}", y=p[..., 0], c=p[..., 1].astype(np.int32), weights=np.array([data.digest(ws)])
    )
    print("replicate forecasts", b, round(process_time() - t, 2), flush=True)


def pcg(w, seed):
    rng = np.random.default_rng(seed)
    step = min(REF // 2, 1 << 15)
    x = np.empty((10, step))
    q = np.zeros(2, np.int32)
    for t in range(2):
        for g in range(0, REF // 2, step):
            rng.standard_normal(out=x)
            q[t] += data.draws(w, step, 0, x=x)
    return q


def observe(b):
    ws = copies(b)
    assert read(f"repeat{b}")["weights"][0] == data.digest(ws)
    t = process_time()
    hit = np.array(
        [[pcg(w, [OFFSET + 6100, b, s, i]) for i, w in enumerate(v)] for s, v in enumerate(ws)]
    )
    save(f"pcg{b}", hit=hit)
    print("PCG64 seconds", b, round(process_time() - t, 2), flush=True)


if __name__ == "__main__":
    for b in map(int, sys.argv[2:]):
        if sys.argv[1] == "predict":
            predict(b)
        elif sys.argv[1] == "observe":
            observe(b)
        else:
            raise ValueError(sys.argv[1])
