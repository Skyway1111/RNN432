"""Predict when rescaling one hidden unit changes the learned comparison.

Finding: research/findings/scaling.md
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np

from az import tiny
from experiments.tiny_forecast import intervals, preflight, q, score

SEEDS = range(864000, 865024)
MODELS = {
    "label": {},
    "radial": dict(correction="radial"),
    "quadratic": dict(correction="quadratic"),
    "sector": dict(correction="sector"),
    "detached": dict(correction="radial", feedback=False),
    "fixed": dict(correction="radial", freeze=True),
}


def design(seeds):
    w = np.stack([tiny.initial(s) for s in seeds])
    a, b = w[:, :2], (w[:, 8:]-w[:, 6:8])/2
    low, high = a/2-2*b, 2*a-b/2
    feasible = (low*high < 0) & ((a-b)[:, ::-1] != 0)
    strength = np.minimum(abs(low), abs(high))
    j = np.where(feasible, strength, -np.inf).argmax(1)
    keep = feasible.any(1)
    w, j = w[keep], j[keep]
    diag = np.ones((len(j), 9, 2))
    diag[np.arange(len(j)), :, j] = 2**np.linspace(-1, 1, 9)
    recurrent = (diag[..., None]/diag[:, :, None]).reshape(len(j), 9, 4)
    scale = np.concatenate([diag, recurrent, 1/diag, 1/diag], axis=2)
    return np.array(seeds)[keep], w[:, None]*scale


def predict(w):
    w = w.reshape(-1, 10)
    pred = [tiny.forecast(w, steps=t, **kw) for kw in MODELS.values() for t in (1024, 1536)]
    return np.stack(pred).reshape(len(MODELS), 2, -1, 9, 10)


def train(item):
    seed, w, offset = item
    z = tiny.train(w, int(seed)+offset)
    return z[[1024, 1536, -1]], np.array([score(v) for v in z[-1]])


def crossing(guess, rule):
    change = np.diff(guess, axis=1) != 0
    return (change.sum(1) == 1) & (guess[:, [0, -1]] == rule[:, [0, -1]]).all(1)


def targets(guess, rule):
    """Pick the two intervals before looking at outcomes."""
    changed = np.diff(guess, axis=1) != 0
    flat = np.diff(rule, axis=1) == 0
    chosen = crossing(guess, rule) & (changed & flat).any(1)
    rows = np.flatnonzero(chosen)
    main = changed[rows].argmax(1)
    sham = flat[rows] & ~changed[rows]
    assert sham.any(1).all()
    near = np.where(sham, abs(np.arange(8) - main[:, None]), np.inf).argmin(1)
    return rows, main, near


def report(starts, forecasts, paths, scores):
    print("SHA256 forecasts", sha256(forecasts.tobytes()).hexdigest())
    n = len(starts)
    rule = q(starts.reshape(-1, 10)).reshape(n, 9)
    assert ((rule[:, 0] != rule[:, -1]) & ((rule[:, 0] == 0) | (rule[:, -1] == 0))).all()
    guesses = dict(zip(MODELS, np.sign(forecasts[:, 1, :, :, :2]).mean(-1)))
    radial = guesses["radial"]
    rows, main, near = targets(radial, rule)
    y, tie, acc = np.moveaxis(scores[:n], -1, 0)
    assert np.isfinite(paths).all() and np.isfinite(scores).all()
    repeat = scores[n:, :, 0]
    print("Feasible starts", n, "repeats", len(repeat), "different winners",
          np.count_nonzero(y[:len(repeat)] != repeat), "/", repeat.size)
    print("Counts of only 0, both, only 1, all-tie by scale")
    print(np.stack([(y == v).sum(0) for v in (1, 0, -1, 2)]))
    base = np.arange(n)
    b = np.where(rule[:, 0] == 0, 0, 8)
    s = 8-b

    def effect(z):
        return z[base, b].astype(float) - z[base, s]

    intervals({"B actual both": y[base, b] == 0, "S actual both": y[base, s] == 0,
               "B-S actual both": effect(y == 0), "B-S predicted both": effect(radial == 0),
               "B-S actual tie": effect(tie), "B-S actual accuracy": effect(acc),
               "support change": y[:, 0] != y[:, -1]}, seed=865100)
    clean = crossing(y, rule)
    print("Observed oriented clean switches", clean.sum(), "predicted", crossing(radial, rule).sum())
    guesses.update(q=rule, both=np.zeros_like(y), unedited=np.broadcast_to(y[:, 4:5], y.shape))

    def table(data):
        measures = {name: r.astype(float) for name, r in data.items()}
        measures.update({"radial minus "+k: measures["radial"]-v for k, v in measures.items() if k != "radial"})
        intervals(measures, seed=865100)

    print("Interior support agreement")
    table({k: (p[:, 1:-1] == y[:, 1:-1]).mean(1) for k, p in guesses.items()})
    print("All nine exact, all starts")
    table({k: (p == y).all(1) for k, p in guesses.items()})
    print("All nine exact on observed clean switches")
    table({k: (p[clean] == y[clean]).all(1) for k, p in guesses.items()})
    changed = np.diff(y, axis=1) != 0
    hit = y == radial
    target, sham = changed[rows, main], changed[rows, near]
    print("Paired adjacent interventions, q unchanged. Target index counts, sham index counts")
    print(np.bincount(main, minlength=8), np.bincount(near, minlength=8))
    intervals({"correct directed switch": hit[rows, main] & hit[rows, main+1],
               "change on target": target, "change on sham": sham,
               "target minus sham": target.astype(float)-sham}, seed=865100)
    print("1024 direction agreement, zeros half")
    for block, sl in [("a", slice(2)), ("R", slice(2, 6))]:
        true = np.sign((paths[:n, 0]-starts)[:, :, sl])
        pred = np.sign((forecasts[:, 0]-starts)[:, :, :, sl])
        print(block)
        table(dict(zip(MODELS, ((1+pred*true)/2).mean((2, 3)))))


def check_invariance(starts):
    phi = np.linspace(0, 2*np.pi, 1024, endpoint=False)
    x, y = np.cos(phi), np.sin(phi)
    error = 0.
    for w in starts:
        a = w[:, :2, None]
        first = a*x
        second = w[:, 2:6].reshape(9, 2, 2) @ np.maximum(first, 0) + a*y
        out = w[:, 6:].reshape(9, 2, 2) @ np.maximum(second, 0)
        for gate in (first, second):
            assert np.all((gate > 0) == (gate[4] > 0))
        error = max(error, np.max(abs(out-out[4])))
    assert error < 1e-12
    print("1024 angles per scale, identical gates, max absolute logit difference", error)


def run(seeds):
    selected, starts = design(seeds)
    check_invariance(starts)
    forecasts = predict(starts)
    jobs = [(seed, w, offset) for k, offset in [(len(selected), 1900000), (64, 2900000)]
            for seed, w in zip(selected[:k], starts[:k])]
    with ThreadPoolExecutor(2) as pool:
        paths, scores = map(np.stack, zip(*pool.map(train, jobs)))
    report(starts, forecasts, paths, scores)


if __name__ == "__main__":
    preflight()
    print(f"CPU FP64 seeds {SEEDS}, PCG64 +1900000, first 64 feasible repeat +2900000")
    print("B=1024, 16384 updates, log2 scales −1 to 1 by .25. 24 forecast blocks of 64 steps.")
    run(SEEDS)
