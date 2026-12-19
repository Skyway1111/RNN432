"""Forecasts at the cut, using no draws or observations beyond it."""
import argparse
import time
from pathlib import Path

import numpy as np

from az import tiny
from experiment import LR, digest, edit
from field import probes
from recount import select

VARIANTS = ("radial", "weak", "fixed", "detached", "zero", "sector")
STOPS = np.r_[np.arange(1, 17), np.arange(20, 129, 4), np.arange(144, 513, 16),
              np.arange(544, 1537, 32)]
INTEGRAL = np.r_[0., LR.cumsum()]


def predict(state, clock, variant):
    """Keep the bias clock at T, integrate the original ARC schedule forward."""
    n, k = state.shape[:2]
    w, m, v = state.reshape(-1, 3, 10).transpose(1, 0, 2)
    t = np.repeat(clock, k)
    if variant == "zero":
        m, v = np.zeros_like(m), np.zeros_like(v)
    if variant == "fixed":
        m = m.copy()
        m[:, 2:6] = 0
    full = variant != "detached"
    last = 0
    samples = []
    for end in STOPS:
        g = tiny.teacher(w, full)
        if variant != "weak":
            g += tiny.confidence(w, "sector" if variant == "sector" else "radial", full)
        if variant == "fixed":
            g[:, 2:6] = 0
        b, c = .9**(end-last), .999**(end-last)
        m = b*m+(1-b)*g
        v = c*v+(1-c)*g*g
        step = (t+end)[:, None]
        u = (m/(1-.9**step))/(np.sqrt(v/(1-.999**step))+1e-8)
        rate = (INTEGRAL[t+end]-INTEGRAL[t+last])[:, None]
        w = (1-.001*rate)*w-rate*u
        if end in (1, 16, 256, 1536):
            samples.append(w[:, :2].reshape(n, k, 2))
        last = end
    assert np.isfinite(w).all() and (w[:, :2] != 0).all()
    return np.stack(samples, axis=1)


def freeze(meta, state):
    initial = np.stack([edit(row, cut)[:12] for row, cut in zip(meta, state)])
    starts = range(0, len(meta), 128)
    outputs = [np.concatenate([predict(initial[i:i+128], meta[i:i+128, 1], name) for i in starts])
               for name in VARIANTS]
    pred = np.sign(np.stack(outputs)[:, :, -1]).mean(-1).astype(np.int8)
    guess = outputs[0]
    probe, constants = map(np.stack, zip(*(probes(row, arms[:, 0]) for row, arms in zip(meta, initial))))
    return dict(pred=pred, guess=guess, probe=probe, constants=constants)


def combine(paths, limit):
    logs, states = [], []
    for path in paths:
        with np.load(path) as z:
            logs.append(z["log"])
            states.append(z["state"])
    log, state = np.concatenate(logs), np.concatenate(states)[:limit]
    assert np.all(np.diff(log[:, 0]) == 1)
    meta = log[log[:, 1] > 0][:limit]
    if len(meta) == limit:
        log = log[log[:, 0] <= meta[-1, 0]]
    assert len(meta) == len(state) > 0
    return dict(log=log, meta=meta, state=state)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("screens", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=1024)
    args = parser.parse_args()
    data = combine(args.screens, args.limit)
    tic = time.process_time()
    out = freeze(data["meta"], data["state"])
    print("cuts N", len(data["meta"]), "sha256 log,state", digest(data["log"], data["state"]))
    print("frozen forecast variants", *VARIANTS, "clock +", [1, 16, 256, 1536], "blocks", len(STOPS))
    print("sha256 pred,guess,probe,constants", digest(*out.values()))
    f = out["pred"][0]
    print("radial predicted L,H differences", (f[:, 0] != f[:, 3]).sum(),
          "adjacent with both target and sham", len(select(f[:, :8])[0]))
    print(f"compute CPU {time.process_time()-tic:.3f} s")
    np.savez(args.output, **data, **out)


if __name__ == "__main__":
    main()
