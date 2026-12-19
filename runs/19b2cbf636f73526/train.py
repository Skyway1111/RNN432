"""Collect matched clamp states, then start otherwise identical continuations."""
from copy import deepcopy
import sys

import numpy as np
import torch

from base import (AGE, AT, POST, PRE, RELEASE, STOPS, batch, install, pack,
                  read, restore, rng, stream_seed, views, write, zoo)

SUBSETS = ("S", "D", "G", "U")
FACTORS = ("Z", "W", "M", "V", "WM", "WV", "MV", "F")
HALF = ("hZ", "hW")
LENGTH = ("lW", "lM", "lF")
EXTRA = ("revW", "mixW", "revM", "mixM", "lift", "keep", "undo", "onlyS", "onlyD")
ARMS = FACTORS + HALF + LENGTH + EXTRA
SHORT = 32
LIMITS = {a: SHORT if a in EXTRA else 64 if a in HALF+LENGTH else 256 for a in ARMS}
REPEAT = ("Z", "W", "M", "V", "F")


def clamp(seed, fork, masks):
    ref = restore(seed, fork["fork"], AGE)
    stream = rng(stream_seed(seed, 1000)).set_state(torch.from_numpy(fork["stream"]))
    states = {a: deepcopy(ref) for a in ("N", "Z", "C", *SUBSETS)}
    r = {a: views(v)[1] for a, v in states.items()}
    o = masks["O"]-16
    diagnostics = []
    for eta in PRE:
        x, labels = batch(stream)
        for a, v in states.items():
            assert v[1].param_groups[0]["lr"] == eta
            zoo.update(v, x, labels["N" if a == "N" else "Z"])
            if a in SUBSETS:
                s = masks[a]-16
                allowed = r[a][s]
                for target, source in zip(views(v), views(states["Z"])):
                    target[:] = source
                r[a][s] = allowed
            if a not in ("N", "Z"):
                r[a][o] = r["N"][o]
                np.testing.assert_array_equal(r[a][o], r["N"][o])
        diagnostics.append(np.linalg.norm(r["N"][o]-r["Z"][o]))
    assert all(st[2].last_epoch == RELEASE for st in states.values())
    out = {a: pack(st) for a, st in states.items()}
    for a in SUBSETS:
        other = np.setdiff1d(np.arange(432), np.r_[masks["O"], masks[a]])
        np.testing.assert_array_equal(out[a][0, other], out["Z"][0, other])
    return dict(**out, path=np.array(diagnostics))


def gifts(cut, masks):
    stock = cut["Z"]
    full = cut["C"].copy()
    o = masks["O"]
    full[:, o] = stock[:, o]
    return stock, full


def start_states(cut, masks, design):
    z, f = gifts(cut, masks)
    out = {a: np.stack([f[i] if a == "F" or k in a else z[i] for i, k in enumerate("WMV")])
           for a in FACTORS}
    for name in HALF + LENGTH:
        out[name] = out[name[1:]]
    for k, a in enumerate("WM"):
        for mode in ("rev", "mix"):
            st = z.copy()
            shift = f[k].astype(float)-z[k]
            st[k] = z[k]+shift*(-1 if mode == "rev" else design["flip"][k])
            out[mode+a] = st
    out["lift"] = cut["C"]
    out["keep"] = np.stack((f[0], *cut["C"][1:]))
    o = masks["O"]
    out["undo"] = z.copy()
    out["undo"][0, o] = cut["N"][0, o]
    for a in ("S", "D"):
        st = z.copy()
        st[0, masks[a]] = cut[a][0, masks[a]]
        out["only"+a] = st
    assert tuple(out) == ARMS
    for a in FACTORS+HALF+LENGTH:
        np.testing.assert_array_equal(out[a][:, o], z[:, o])
    return out


def run(seed, cut, masks, design, repeat=False):
    starts = start_states(cut, masks, design)
    arms = REPEAT if repeat else ARMS
    stream = rng(stream_seed(seed, 3000 if repeat else 2000))
    ref = restore(seed, cut["Z"], RELEASE)
    states = {a: deepcopy(ref) for a in arms}
    for a in arms:
        install(states[a], starts[a])
    weights = {a: views(st) for a, st in states.items()}
    old = {a: starts[a][0].astype(float) for a in arms}
    history = {a:[starts[a][0]] for a in arms}
    stats = np.zeros((len(arms), 6))
    for t, eta in enumerate(POST, 1):
        x, labels = batch(stream)
        for j, a in enumerate(arms):
            if t > LIMITS[a]:
                continue
            st = states[a]
            assert st[1].param_groups[0]["lr"] == eta
            if a in HALF:
                st[1].param_groups[0]["lr"] *= .5
            zoo.update(st, x, labels["Z"])
            w = np.concatenate(weights[a]).astype(float)
            step = w-old[a]
            length = np.linalg.norm(step)
            err = 0.
            if a == "Z":
                size = length
                base = step
            if a in LENGTH:
                w = old[a] + step*(size/length)
                for dest, src in zip(weights[a], np.split(w, [16, 272])):
                    dest[:] = src
                w = np.concatenate(weights[a]).astype(float)
                step = w-old[a]
                err = abs(np.linalg.norm(step)/size-1)
            metrics = stats[j]
            metrics[0] += length
            metrics[1] += np.linalg.norm(step)
            metrics[2] += np.linalg.norm(step-base)
            metrics[3] = max(err, metrics[3])
            if t == 1:
                metrics[4:] = np.linalg.norm(step), np.linalg.norm(step-base)
            old[a] = w
            if t in AT:
                history[a].append(w.astype(np.float32))
    assert stats[:, 3].max() < .001
    assert all(st[2].last_epoch == RELEASE+LIMITS[a] for a, st in states.items())
    return dict(**{a:np.stack(history[a]) for a in arms}, steps=stats)


if __name__ == "__main__":
    job = sys.argv[1]
    for seed in range(*map(int, sys.argv[2:])):
        masks = read("mask", seed)
        if job == "cut":
            write("cut", seed, **clamp(seed, read("fork", seed), masks))
        else:
            assert job in ("trial", "repeat")
            write(job, seed, **run(seed, read("cut", seed), masks, read("pred", seed), job=="repeat"))
