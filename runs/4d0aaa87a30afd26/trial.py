"""Run --check on development data, then one held-out base per process."""
import hashlib
import resource
import sys
import time
from pathlib import Path

import numpy as np
import torch

from az.estimators import lattice, race_local
from az.model import DATA, NAMES, SAMPLE_OPS, load, logits, noisy
from events import GAP, REPLAY, classify, diagnostics
from recheck import (LAYOUT, METHODS, RANDOM, REPS, block, dense, layouts, orient, predict)

HERE = Path(__file__).resolve().parent
SIGMAS, COPIES = (.002, .004), 96
NOISE, TRUTH, IID, BOOT = 8177948, 318215, 318216, 318217
BUDGETS = (2_160_000, 4_320_000, 8_640_000)
N = 1 << 20
CHECK = 8


def digest():
    h = hashlib.sha256()
    for f in ("recheck.py", "events.py", "trial.py", "report.py"):
        h.update((HERE/f).read_bytes())
    h.update((DATA/"models.npz").read_bytes())
    return h.hexdigest()


def accuracy(w, i, s):
    rng = np.random.default_rng([TRUTH, i, s])
    halves = np.zeros(2, dtype=int)
    for j in range(N//8192):
        x = rng.standard_normal((8192, 10))
        q = x.argpartition(8, axis=1)[:, 8]
        halves[2*j*8192//N] += np.count_nonzero(classify(w, x) == q)
    return halves


def compare(w, f, keys, est, cost, first, smoke):
    """Check online stopping and the arithmetic actually incurred, including screening."""
    times = np.zeros(len(METHODS))
    for rep, n in ([(0, 8), (0, 1), (4, 3), (15, 11), (1, 16)] if smoke else [(0, 8)]):
        g = block(f, n, rep)
        rows = np.arange(1440)
        slots = rows[8*(rows//720) + rows % 8 < n] + rep*1440
        sub = keys.reshape(-1, 2)[slots].ravel()
        for a, method in enumerate(METHODS):
            t = time.perf_counter()
            pr, ops = predict(w, g, sub, method)
            mu = pr.reshape(-1, 2).mean(1) @ g.mass
            times[a] = time.perf_counter() - t
            np.testing.assert_allclose(mu, est[a, rep, n-1], rtol=0, atol=1e-11)
            assert ops == cost[a, rep, n-1]
            if n == 8:
                np.testing.assert_allclose(pr, first[0][a], rtol=0, atol=1e-9)
            if method == "S":
                lib, work = race_local.predict(w, g, "secant")
                np.testing.assert_allclose(lib.T.ravel(), pr, rtol=0, atol=1e-9)
                assert ops == work + 1200*len(g.x)
    return times


def evaluate(w, i, s, smoke=False):
    t = time.perf_counter()
    f = layouts(i)
    keys = np.random.default_rng([RANDOM, i]).random(2*len(f.x))
    setup = (time.perf_counter()-t)/(2*REPS)
    cpu = [time.process_time()]
    est, cost, first = dense(w, f, keys)
    warm = compare(w, f, keys, est, cost, first, smoke)
    cpu.append(time.process_time())
    lat, iid, lt, it = np.empty((4, len(BUDGETS)))
    rng = np.random.default_rng([IID, i, s])
    for a, budget in enumerate(BUDGETS):
        t = time.perf_counter()
        lat[a], work = lattice.estimate(w, budget)
        lt[a] = time.perf_counter()-t
        assert work == budget
        t = time.perf_counter()
        x = rng.standard_normal((budget//SAMPLE_OPS, 10))
        iid[a] = np.mean(classify(w, x) == x.argpartition(8, axis=1)[:, 8])
        it[a] = time.perf_counter()-t
    cpu.append(time.process_time())
    stats, anchor = diagnostics(w, block(f), first, np.random.default_rng([GAP, i]))
    again = np.full_like(stats, np.nan)
    if i % COPIES < CHECK or smoke:
        again = diagnostics(w, block(f), first, np.random.default_rng([REPLAY, i]))[0]
    cpu.append(time.process_time())
    hits = accuracy(w, i, s)
    cpu.append(time.process_time())
    # Sufficient statistics for expected single-layout loss. No averaging of predictions for credit.
    return dict(avg=est.mean(1), var=est.var(1), cost=cost.mean(1), n8=est[:, 0, 7], anchor=anchor,
                lat=lat, iid=iid, stats=stats, again=again, hits=hits, cpu=np.diff(cpu),
                setup=setup, warm=warm, lattice_wall=lt, iid_wall=it)


def check():
    # Published s1 direction and separate, clean-model smoke only.
    w = load("example")
    f = layouts(989818, 2)
    for n in (1, 5, 8, 9, 16):
        g = block(f, n)
        l = orient(g)
        np.testing.assert_allclose(g.mass[g.upper].sum(), 1/3)
        if n == 8:
            for side in (False, True):
                fam = np.stack((l.p, l.q, l.r), axis=1)[l.upper == side]
                assert len(np.unique(fam, axis=0)) == 720
        x = g.x[l.face].copy()
        row = np.arange(len(x))
        x[row, l.p] += g.move[l.face, 0, 0]
        x[row, l.q] += g.move[l.face, 0, 1]
        np.testing.assert_array_equal(x.argsort(1)[:, -3:], np.column_stack([l.r, l.q, l.p]))
        np.testing.assert_array_equal(classify(w, x), logits([w], torch.tensor(x[None]))[0].argmax(1).numpy())
    dev = noisy(load("s1"), .004, 1, 900733)[0]
    sample = evaluate(dev, 989818, 0, smoke=True)
    assert all(np.isfinite(a).all() for a in sample.values())
    print("PASS exact-law mass and 720 families per side, true labels, NumPy vs torch, 5 prefixes, "
          "6 online vs replay estimators, library secant, work, interventions, nonfinite checks.")
    print("Prior s1 development smoke section CPU seconds", sample["cpu"], "total CPU", time.process_time(),
          "peak KiB", resource.getrusage(0).ru_maxrss)


def run(base):
    name = NAMES[base]
    start = time.perf_counter()
    weights = [noisy(load(name), sigma, COPIES, NOISE+base) for sigma in SIGMAS]
    t = time.perf_counter()
    for budget in BUDGETS:
        lattice.estimate(weights[0][0], budget)
    cold = time.perf_counter()-t
    rows = []
    for j in range(COPIES):
        for s in range(2):
            rows.append(evaluate(weights[s][j], base*COPIES+j, s))
        if (j+1) % 16 == 0:
            print(name, j+1, "pairs CPU", round(time.process_time(), 3),
                  "wall", round(time.perf_counter()-start, 3), "peak KiB", resource.getrusage(0).ru_maxrss,
                  flush=True)
    raw = {k: np.asarray([row[k] for row in rows]) for k in rows[0]}
    total = [time.process_time(), time.perf_counter()-start, resource.getrusage(0).ru_maxrss]
    np.savez_compressed(HERE/(name+".npz"), digest=digest(), cold=cold, total=total, **raw)


if __name__ == "__main__":
    assert torch.get_num_threads() <= 2 and not torch.cuda.is_available()
    if sys.argv[1] == "--check":
        check()
    else:
        run(int(sys.argv[1]))
