"""Check both accuracy estimators on new noise around ARC's development example.
Finding: research/angles/strata.md
"""

import sys
from pathlib import Path

import numpy as np

from az import model, panel
from az.estimators import rivals, strata
from az.field import pack

FILE = Path(__file__).resolve().parents[1] / "results/experiments/example_noise.npz"
CAPS = strata.CAPS
SCALES = (.002, .004)
DIRECTIONS, N = 384, 2**19


def copies():
    noise = np.random.default_rng(41388191).standard_normal((DIRECTIONS, 1, 432))
    return pack(model.load("example")).astype(float) + np.array(SCALES)[None, :, None] * noise


def predict(w):
    for b, pair in enumerate(w):
        for s, theta in enumerate(pair):
            for k, cap in enumerate(CAPS):
                row = [strata.estimate(theta, cap, rule=r) for r in ("switch", "mass", "uniform")]
                row.append(rivals.estimate(theta, cap))
                assert all(0 < cost <= cap for _, cost in row)
                yield b, s, k, np.array(row).T


def reference(b, pair):
    rng = np.random.default_rng([41388192, b])
    hits = np.zeros(2, dtype=np.int64)
    for _ in range(N // 16384):
        y, t = panel.choices(pair, rng.standard_normal((16384, 10)))
        hits += (y == t).sum(1)
    return hits


def measure(w):
    pred = np.empty((DIRECTIONS, 2, len(CAPS), 4))
    cost = np.empty_like(pred, dtype=np.int64)
    for b, s, k, row in predict(w):
        pred[b, s, k], cost[b, s, k] = row
    hits = np.stack([reference(b, pair) for b, pair in enumerate(w)])
    np.savez_compressed(FILE, pred=pred, cost=cost, hits=hits)


def ratios(z):
    r = z[..., :4] / z[..., 4:]
    return np.concatenate([r, r[..., :1] - r[..., 1:]], axis=-1)


def score(pred, hits):
    p = hits / N
    v = p * (1 - p) * N / (N - 1)
    loss = (pred - p[:, :, None, None]) ** 2 - v[:, :, None, None] / N
    iid = v[:, :, None] / (np.array(CAPS) // model.SAMPLE_OPS)
    data = np.concatenate([loss, iid[..., None]], axis=-1)
    point = ratios(data.mean(0))
    rng = np.random.default_rng(41388193)
    boot = rng.multinomial(DIRECTIONS, np.full(DIRECTIONS, 1 / DIRECTIONS), size=20000) / DIRECTIONS
    rep = ratios(np.einsum("db,bijk->dijk", boot, data, optimize=True))
    sd = rep.std(0, ddof=1)
    radius = sd * np.quantile(np.max(np.abs((rep - point) / sd), axis=(1, 2, 3)), .95)
    print(f"ARC example (development base), {DIRECTIONS} paired directions, {N} reference inputs per direction.")
    print("Mean accuracies at .002 and .004", p.mean(0).round(6))
    print("Reference-corrected MSE / dense iid at full cap. Bootstrap joint 95% over all 56 contrasts.")
    print("Differences use switch minus control, in dense iid units. Last two columns are RMSE in accuracy points.")
    print("sigma cap(M)  switch [low, high]  mass  uniform  sweep [low, high]   switch RMSE  iid RMSE")
    for s, sigma in enumerate(SCALES):
        for k, cap in enumerate(CAPS):
            r, d = point[s, k], radius[s, k]
            rmse = 100 * np.sqrt(data[:, s, k].mean(0))
            print(f"{sigma:.3f} {cap/1e6:5.1f}  {r[0]:.4f} [{r[0]-d[0]:.4f}, {r[0]+d[0]:.4f}] "
                  f"{r[1]:.4f} {r[2]:.4f} {r[3]:.4f} [{r[3]-d[3]:.4f}, {r[3]+d[3]:.4f}] "
                  f"{rmse[0]:9.4f} {rmse[4]:9.4f}")
    for j, name in enumerate(("mass", "uniform", "sweep"), 4):
        print(f"switch minus {name}, bounds for .002 then .004 by cap")
        print(np.round(np.stack([point[..., j] - radius[..., j], point[..., j] + radius[..., j]], -1), 5))


if __name__ == "__main__":
    w = copies()
    if "--rebuild" in sys.argv:
        measure(w)
    with np.load(FILE) as z:
        pred, cost, hits = z["pred"], z["cost"], z["hits"]
    if "--verify" in sys.argv or "--verify-all" in sys.argv:
        check = w if "--verify-all" in sys.argv else w[:1]
        for b, s, k, (y, work) in predict(check):
            np.testing.assert_array_equal(work, cost[b, s, k])
            np.testing.assert_allclose(y, pred[b, s, k], rtol=0, atol=1e-7)
        for b, pair in enumerate(check):
            np.testing.assert_array_equal(reference(b, pair), hits[b])
    score(pred, hits)
