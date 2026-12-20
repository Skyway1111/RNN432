"""Evaluate every scheduled checkpoint on fresh Gaussian rows, paired across all arms."""

import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import logsumexp, softmax

from az.field import states, unpack
from az.panel import choices
from experiments.lessons.train import END, LESSON, ROOT, STEP, elapsed, save

AGES = (4096, LESSON, LESSON + STEP, 16384, END)
SCORES = (
    "accuracy",
    "confidence",
    "ce",
    "scaled_ce",
    "inverse_temperature",
    "spread",
    "slope",
)


def hit(accuracy, target=0.75):
    """First of three passes. First untestable step is the restricted time for misses."""
    good = np.lib.stride_tricks.sliding_window_view(accuracy >= target, 3, axis=-1).all(
        -1
    )
    return STEP * np.where(good.any(-1), good.argmax(-1) + 1, good.shape[-1] + 1)


def calibration(w, x, y, pred):
    u = unpack(w.astype(float), 16, 10)
    h, _ = states(u, x)
    z = h[-1] @ u.Wo.T
    np.testing.assert_array_equal(z.argmax(1), pred)
    z -= z[np.arange(len(y)), y, None]
    a, b = np.split(z, 2)

    def slope(q, scale):
        return (softmax(q * scale, axis=1) * q).sum() / len(q)

    # The log-loss is convex in inverse temperature. Fit on a, score on b.
    scale = (
        0
        if slope(a, 0) >= 0
        else 16
        if slope(a, 16) <= 0
        else brentq(lambda t: slope(a, t), 0, 16)
    )
    return [
        (pred[len(a) :] == y[len(a) :]).mean(),
        softmax(b, axis=1).max(1).mean(),
        logsumexp(b, axis=1).mean(),
        logsumexp(scale * b, axis=1).mean(),
        scale,
        np.sqrt(b.var(1).mean()),
        slope(b, 1),
    ]


def measure(i, w, n=32768, *, keys=(ROOT + 4000, ROOT + 5000)):
    """Each check uses two independent panels. The combined fraction defines a pass."""
    rng = [np.random.default_rng(seed + i) for seed in keys]
    acc, top, calib = [], [], []
    a = elapsed()
    for j in range(w.shape[2]):
        x = np.stack([g.normal(size=(n // 2, 10)) for g in rng]).reshape(n, 10)
        v = w[:, :, j].astype(float)
        pred, y = choices(v, x)
        np.testing.assert_array_equal(y, x.argsort(1)[:, -2])
        shape = (*v.shape[:2], 2, -1)
        acc.append((pred == y).reshape(shape).mean(-1))
        top.append((pred == x.argmax(1)).reshape(shape).mean(-1))
        if (j + 1) * STEP in AGES:
            # Sample both panels at the same ages, never use scores to pick the training rows.
            idx = np.r_[0 : n // 8, n // 2 : n // 2 + n // 8]
            calib.append(
                [
                    [
                        calibration(t, x[idx], y[idx], p[idx])
                        for t, p in zip(row, q, strict=True)
                    ]
                    for row, q in zip(v, pred, strict=True)
                ]
            )
    return {
        "acc": np.stack(acc, -1),
        "top": np.stack(top, -1),
        "calibration": np.stack(calib, 2),
        "ages": AGES,
        "scores": SCORES,
        "rows": n,
        "evaluation": elapsed() - a,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("indices", nargs="+", type=int)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for i in a.indices:
        target = a.root / f"score-{i}.npz"
        if not a.check and (target.exists() or target.with_suffix(".part").exists()):
            raise FileExistsError(target)
        with np.load(a.root / f"train-{i}.npz") as d:
            assert int(d["index"]) == i
            rules = d["rules"]
            w = d["states"][:, :, :, 0]
        if a.check:
            w = w[:2]
            tests = np.array(
                [[0, 0, 1, 1, 1, 0], [1, 1, 0, 1, 1, 0], [1, 1, 1, 1, 1, 1]]
            )
            np.testing.assert_array_equal(hit(tests), STEP * np.array([3, 5, 1]))
        metrics = measure(i, w, 512 if a.check else 32768)
        if not a.check:
            save(target, index=i, rules=rules, **metrics)
        print(i, "evaluation time", metrics["evaluation"], "arms", len(w), flush=True)


if __name__ == "__main__":
    main()
