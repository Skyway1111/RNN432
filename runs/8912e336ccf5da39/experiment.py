"""Freeze forecasts, then run independent iid and conditional reference panels."""

import hashlib
import os
import sys
import time
from pathlib import Path

import gap
import numpy as np
from gap import BUDGETS, geometry, multiplicity, pack, predict
from reference import CLEAN_REF, NAMES, REF, ROOT, N, base, classify, panel, weights
from scipy.special import ndtr, ndtri

OUT = Path(os.getenv("RUN_OUT", ROOT / ".cache/replay"))
NC = 128
NA = 64
NALT = 12
STRATA = 64
SAMPLE = 2880
METHODS = (
    "gap",
    "plain",
    "straight",
    "bend",
    "denser",
    "dense",
    "fixed",
    "legacy",
    "full",
    "fixedfull",
    "secant",
    "mean",
    "lattice",
)
COND = ("gap", "plain", "straight", "bend", "fixed", "full")


def policies(B):
    f, r = geometry(multiplicity(B))
    straight = f.copy()
    straight[:, 21:] = 1.0
    more, r2 = geometry((B - 50000) // 330000)
    return (
        (f, r, B, gap.PRIMARY),
        (f, r, B, gap.NO_SPLIT),
        (straight, r, B, gap.SECANT),
        (f, r, B, gap.SECANT),
        (more, r2, B, gap.NO_SPLIT),
        (f, r, B, gap.DENSE),
        (f, r, B, gap.FROZEN),
        (f, r, B, gap.LEGACY),
        (f, r, 100_000_000, gap.PRIMARY),
        (f, r, 100_000_000, gap.FROZEN),
    )


def digest(probs):
    return np.frombuffer(hashlib.sha256(probs.tobytes()).digest(), dtype=np.uint8)


def forecasts(n=N, dev=False):
    import torch

    from az.estimators import lattice, race_local
    from az.model import W, noisy

    torch.set_num_threads(1)
    assert lattice.DEV == "cpu"
    tic = time.process_time()
    shape = (6, 2, n, len(BUDGETS))
    y = np.empty((*shape, len(METHODS)))
    ops = np.empty_like(y, dtype=np.int32)
    cuts = np.zeros((*y.shape, 2), np.int16)
    counters = np.empty((*shape, len(gap.COUNTERS)), np.int32)
    hashes = np.empty((6, 2, min(n, NC), len(COND), 32), np.uint8)
    alt = np.empty((6, 2, min(n, NA), len(BUDGETS), NALT))
    alt_ops = np.empty_like(alt, dtype=np.int32)
    clean = np.empty((6, len(BUDGETS), 2))
    for k, B in enumerate(BUDGETS):
        runs = policies(B)
        other = [geometry(multiplicity(B), (2072000 if dev else 2061000) + i) for i in range(NALT)]
        for b in range(6):
            clean[b, k] = gap.estimate(base(b), B)
            for s in (0, 1):
                ws = noisy(W(*base(b)), (0.002, 0.004)[s], n, (2070000 if dev else 2060000) + b)
                for j, w in enumerate(ws):
                    ix = (b, s, j, k)
                    v = pack(w)
                    assert np.array_equal(v, pack(weights(b, j, s, dev)))
                    for m, run in enumerate(runs):
                        name = METHODS[m]
                        conditional = k == 3 and j < NC and name in COND
                        pred, c, ray = predict(v, *run, probs=conditional)
                        if m == 0:
                            counters[ix] = c
                        if conditional:
                            assert (
                                abs(pred - ray.mean()) < 1.0e-12
                                and ray.min() >= -1e-12
                                and ray.max() <= 1 + 1e-12
                            )
                            hashes[b, s, j, COND.index(name)] = digest(ray)
                        y[(*ix, m)] = pred
                        ops[(*ix, m)] = c[0]
                        cuts[(*ix, m)] = c[3:5]
                    for m, mode in enumerate(["secant", "mean"], len(runs)):
                        y[(*ix, m)], ops[(*ix, m)] = race_local.solve(w, B // 900000, mode)
                    y[(*ix, -1)], ops[(*ix, -1)] = lattice.estimate(w, B)
                    if j < NA:
                        for a, (f, r) in enumerate(other):
                            value, ct, _ = predict(v, f, r, B)
                            alt[(*ix, a)] = value
                            alt_ops[(*ix, a)] = ct[0]
            print("predictions", B, NAMES[b], n, "CPU", round(time.process_time() - tic, 2), flush=True)
    assert np.isfinite(y).all() and y.min() >= 0 and y.max() <= 1 and (ops[..., 0] <= BUDGETS).all()
    assert np.all(ops > 0) and (alt_ops <= np.array(BUDGETS)[:, None]).all()
    np.savez_compressed(
        OUT / "forecast.npz",
        y=y,
        ops=ops,
        cuts=cuts,
        counters=counters,
        alt=alt,
        alt_ops=alt_ops,
        clean=clean,
        hashes=hashes,
        methods=METHODS,
        cond=COND,
    )


def oriented(f):
    """Construct both orientations before exposing the independent exponential D."""
    x = np.repeat(f[:, :10], 2, axis=0)
    q = f[:, 10:12].astype(int).ravel()
    p = np.where(f[:, 13:14] > 0, f[:, [11, 10]], f[:, 12:13]).astype(int).ravel()
    return x, p, q


def conditional_truth(w, f, seed):
    x, p, q = oriented(f)
    rows = np.arange(len(x))
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(2):
        v = (np.arange(STRATA) + rng.random((len(x), STRATA))) / STRATA
        xp = np.repeat(x[:, None, :], STRATA, axis=1)
        xp[rows, :, p] = -ndtri(ndtr(-x[rows, p])[:, None] * v ** (2 / 3))
        xp[rows, :, q] = -ndtri(ndtr(-x[rows, q])[:, None] * v ** (1 / 3))
        _, labels = classify(w, xp.reshape(-1, 10).T.copy(), True)
        out.append((labels.reshape(v.shape) == q[:, None]).sum(1))
    return np.array(out, np.uint8)


def trial(w, counts, seed):
    rng = np.random.default_rng(seed)
    n = int(np.max(counts))
    x = rng.standard_normal((10, (n + 7) // 8 * 8))
    _, labels = classify(w, x, True)
    hit = labels == x.argsort(0)[-2]
    return hit.cumsum()[counts - 1]


def references(b, n=N, dev=False):
    with np.load(OUT / "forecast.npz") as z:
        k = z["ops"][b, ..., 0] // SAMPLE
        hashes = z["hashes"][b]
    assert k.shape == (2, n, 4)
    root = 2070000 if dev else 2060000
    tic = time.process_time()
    truth = np.empty((2, n, 2), np.int32)
    iid = np.empty((2, n, 2, 4), np.int32)
    runs = policies(BUDGETS[-1])
    f = runs[0][0]
    cond = np.empty((2, min(n, NC), 2, 2 * len(f)), np.uint8)
    err = np.empty((2, min(n, NC), len(COND), 4))
    for s, j in np.ndindex(2, n):
        w = weights(b, j, s, dev)
        truth[s, j] = panel(w, [root + 100, b, j, s], REF)
        iid[s, j] = trial(w, np.stack([k[s, j], np.array(BUDGETS) // SAMPLE]), [root + 200, b, j, s])
        if j < NC:
            cond[s, j] = conditional_truth(w, f, [root + 300, b, j, s])
            left, right = cond[s, j] / STRATA
            for m, name in enumerate(COND):
                _, _, pred = predict(pack(w), *runs[METHODS.index(name)], probs=True)
                assert np.array_equal(digest(pred), hashes[s, j, m])
                sq = (pred - left) * (pred - right)
                d = pred - 0.5 * (left + right)
                upper = np.repeat(f[:, 13] > 0, 2)
                err[s, j, m] = sq.mean(), d.mean(), sq[upper].mean(), sq[~upper].mean()
        if (j + 1) % 64 == 0 or j + 1 == n:
            print("reference", NAMES[b], s, j + 1, "CPU", round(time.process_time() - tic, 1), flush=True)
    clean = panel(base(b), [root + 400, b], CLEAN_REF)
    np.savez_compressed(OUT / f"truth{b}.npz", truth=truth, iid=iid, cond=cond, err=err, clean=clean)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "forecast":
        forecasts()
    elif sys.argv[1] == "reference":
        for b in map(int, sys.argv[2:]):
            references(b)
    elif sys.argv[1] == "smoke":
        OUT = ROOT / ".cache/smoke"
        OUT.mkdir(exist_ok=True)
        forecasts(2, True)
        for b in range(6):
            references(b, 2, True)
    else:
        raise ValueError(sys.argv)
