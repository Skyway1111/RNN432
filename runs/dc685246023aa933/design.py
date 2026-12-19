"""Choose the interventions and save every forecast before opening outcomes."""
import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

from probe import (COLUMNS, E, META, chord, closest, density, direction, drive,
                   extremes, flux, histories, models, pairs, redraw, split, sweep)

ROOT = Path(os.environ["TMPDIR"])
FAMILIES = ("path", "same", "random", "nearest", "pulse", "leaders", "past",
            "future", "redraw", "position", "sec04", "sec01", "rank",
            "fixed", "age", "A_slot", "B_slot", "swap", "linear")
ROUTES = ("align", "shuffle", "direct", "sec04", "sec01", "position")
RULES = ("path", "sec04", "sec01", "nearest", "pulse", "rank")
SAMPLES = {"dev": 512, "held": 2048, "repeat": 512}


def indices(phase):
    return range(16) if phase == "dev" else range(16, 192)


def layout(phase, i):
    return ROOT/f"{phase}-{i}.npz"


def digest(d):
    h = hashlib.sha256()
    for k, a in sorted(d.items()):
        a = np.asarray(a)
        h.update(str((k, a.dtype.str, a.shape)).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def seed_set(phase, i):
    roots = {"dev": range(5150000, 5150004), "held": (5151000, 5152000, 5153000, 5154000),
             "repeat": range(5155000, 5155004)}
    return [[s, i] for s in roots[phase]]


def templates(w, arrival, leader, second):
    # Each of the 168 ordered slot triples occurs once. No natural activations.
    t, a, b = np.array([(k, i, j) for k in range(2, 9) for i in range(k)
                        for j in range(k) if i != j], np.int32).T.copy()
    x, u = np.zeros((len(t), 10)), np.full(len(t), .38)
    x[np.arange(len(t)), a] = 1.54
    x[np.arange(len(t)), b] = 1.
    z = drive(w, x, t)
    q, alpha = flux(w, x, t, u, z, sweep(w, x, t, u, z), "dispatch")
    width = np.ptp(q, axis=1, keepdims=True)
    norm = np.divide(q, width, out=np.zeros_like(q), where=width != 0)
    index = np.full((10, 10, 10), -1)
    index[t, a, b] = np.arange(len(t))
    loc = index[arrival, leader, second]
    assert min(loc) >= 0

    def group(key):
        total = np.zeros((100, 16))
        np.add.at(total, key, norm)
        return extremes(total[key[loc]])

    wi, r, o = split(w)
    ungated = o[b]-o[t]
    for k in range(1, 8):
        ungated = np.where(t[:, None]+k < 10, ungated @ r, ungated)
    ctrl = dict(position=extremes(q[loc]), fixed=group(t*0), age=group(t),
                A_slot=group(t*10+a), B_slot=group(t*10+b),
                swap=extremes(q[index[arrival, second, leader]]),
                linear=extremes((ungated*wi)[loc]))
    return ctrl, alpha[loc]


def design(w, phase, i):
    n = SAMPLES[phase]
    data, random, refill, shuffle = seed_set(phase, i)
    x, t, u, a, b, r = histories(n, data)
    z = drive(w, x, t)
    ints = sweep(w, x, t, u, z)
    q, parts, sec, rows, stats = flux(w, x, t, u, z, ints, full=True)
    sel = extremes(q)
    near, pulse = closest(w, z, a, b)

    def simplified(y, level=u):
        h = drive(w, y, t)
        return extremes(flux(w, y, t, level, h, sweep(w, y, t, level, h)))

    idx = np.arange(n)
    leaders = np.zeros_like(x)
    leaders[idx[:, None], r[:, -2:]] = np.stack([b, a], axis=1)
    position, rows["position"] = templates(w, t, r[:, -1], r[:, -2])
    # Local rival score using only rank-tie locations, with no actual interval endpoints.
    fa, fb = density(a, u)[:, None], density(b, u)[:, None]
    rank = (fa*chord(w, x, t, z, a, r[:, -1], .04)[0]
            - fb*chord(w, x, t, z, b, r[:, -2], .04)[0])
    controls = {
        "path": sel, "same": sel, "random": pairs(n, random), "nearest": near,
        "pulse": pulse, "leaders": simplified(leaders),
        "past": simplified(np.where(COLUMNS < t[:, None], leaders, x)),
        "future": simplified(np.where(COLUMNS > t[:, None], leaders, x)),
        "redraw": simplified(redraw(x, u, r, refill)),
        **position,
        "sec04": extremes(sec["sec04"]), "sec01": extremes(sec["sec01"]),
        "rank": extremes(rank)}
    chosen = np.stack([controls[k] for k in FAMILIES]).astype(np.int8)
    assert np.all(chosen[:, :, 0] != chosen[:, :, 1])
    # Same number of sign flips among exactly the same nonzero receivers.
    alpha = rows["align"]
    key = np.random.default_rng(shuffle).random(alpha.shape)
    order = np.argsort(np.argsort(np.where(alpha == 0, np.inf, key), axis=1), axis=1)
    rows["shuffle"] = np.where(order < (alpha < 0).sum(axis=1, keepdims=True), -1., 1.)
    signs = np.stack([np.where(rows[k] < 0, -1, 1) for k in ROUTES]).astype(np.int8)

    def identity(v):
        return fa*E[v[:, 0]] - fb*E[v[:, 1]]

    rules = {"path": q, **sec, "nearest": identity(near), "pulse": identity(pulse),
             "rank": rank}
    actions = np.stack([direction(v, k == 1) for k, v in enumerate(chosen[:3])])
    slopes = np.stack([(actions*rules[k]).sum(axis=2) for k in RULES])
    edge = (actions[0]*parts).sum(axis=2)
    dispatch = np.stack([(alpha*s).sum(axis=1) for s in signs[:-1]])
    d = dict(x=x, t=t, u=u, z=z, ints=ints, chosen=chosen, signs=signs, slopes=slopes,
             edge=edge, dispatch=dispatch, alpha=alpha,
             detector=q[idx, pulse[:, 0]], source=q[idx[:, None], sel])
    assert all(np.isfinite(v).all() for k, v in d.items() if k != "ints")
    assert not np.isnan(ints).any()
    return d, stats


def prepare(phase):
    start = time.process_time()
    w = models()
    records, checks = [], []
    for i in indices(phase):
        d, stats = design(w[i], phase, i)
        records.append(digest(d))
        checks.append(stats)
        np.savez(layout(phase, i), **d)
    key = hashlib.sha256("".join(records).encode()).hexdigest()
    (ROOT/f"{phase}.sha").write_text(key)
    print("design", phase, "starts", len(records), "n/start", SAMPLES[phase],
          "history/random/redraw/shuffle seeds", seed_set(phase, indices(phase).start),
          "second index per model", flush=True)
    print("data sha256", hashlib.sha256(META.read_bytes()).hexdigest())
    print("sealed arrays", key)
    for k in checks[0]:
        op = max if k.endswith("error") else sum
        print(k, op(m[k] for m in checks))
    print("prepare CPU", round(time.process_time()-start, 3), flush=True)


def verify(phase):
    hashes = []
    for i in indices(phase):
        with np.load(layout(phase, i)) as d:
            hashes.append(digest(d))
    key = hashlib.sha256("".join(hashes).encode()).hexdigest()
    assert key == (ROOT/f"{phase}.sha").read_text()
    print("verified before intervention", phase, key, flush=True)


if __name__ == "__main__":
    prepare(sys.argv[1])
