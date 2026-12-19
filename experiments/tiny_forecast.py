"""Can the label term of the gradient alone predict the comparison learned at warmup?

Finding: research/findings/basins.md
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256

import numpy as np
import torch

from az import tiny
from az.zoo import checkpoint
from experiments.tiny_sectors import sectors

SEEDS = range(922000, 923024)
TIMES = [0, 512, 1024, 1536, tiny.WARMUP]


def score(w):
    mass = np.zeros((3, 2))
    signs = set()
    for p, sign, y in sectors(tiny.unpack(w)):
        signs.add(sign)
        mass[sign+1, y] += p
    side = 2 if signs == {0} else (-1 in signs) - (1 in signs)
    return side, mass[1].sum(), mass[0, 0] + mass[2, 1] + mass[1, 0]


def q(w):
    return np.sign(w[:, :2] - (w[:, 8:]-w[:, 6:8])/2).mean(1)


def predictions(w):
    return np.stack([tiny.forecast(w), tiny.forecast(w, feedback=False), tiny.forecast(w, freeze=True),
                     tiny.forecast(w, steps=512), tiny.teacher(w)])


def intervals(rows, seed=922):
    """Equal weight per initialization, paired across methods and edges."""
    data = np.stack(list(rows.values()), axis=1).astype(float)
    rng = np.random.default_rng(seed)
    n = len(data)
    boot = np.concatenate([data[rng.integers(n, size=(100, n))].mean(1) for _ in range(100)])
    print(f"N={n} mean, paired 95% percentile intervals (PCG64 seed {seed}, 10000 resamples)")
    for name, mean, (lo, hi) in zip(rows, data.mean(0), np.quantile(boot, [.025, .975], axis=0).T):
        print(f"{name:26} {mean: .6f} [{lo: .6f}, {hi: .6f}]")


def report(preds, paths, scores):
    full, detached, frozen, early, gradient = preds
    print("SHA256 forecast float64", sha256(preds.tobytes()).hexdigest())
    w, step512, step1024 = paths[:, :3].transpose(1, 0, 2)
    actual, ties, acc = scores.T
    guess = np.sign(full[:, :2]).mean(1)
    hit = (guess == actual).astype(float)
    print("signed strict winners    0-only   both 1-only all-tie")
    for side in (1, 0, -1):
        print(f"predicted {side:+}", *(sum((guess == side) & (actual == v)) for v in (1, 0, -1, 2)))
    print("correct", int(hit.sum()), "of", len(hit))
    rows = {"support, teacher": hit}
    for name, rival in [("both", np.zeros_like(actual)), ("input", np.sign(w[:, :2]).mean(1)),
                        ("q", q(w)), ("no feedback", np.sign(detached[:, :2]).mean(1)),
                        ("fixed R gradient", np.sign(frozen[:, :2]).mean(1)),
                        ("observed q512", q(step512)), ("observed q1024", q(step1024))]:
        rows[name] = rival == actual
        rows["lift over "+name] = hit - rows[name]

    def edges(v):
        return np.sign(v[:, 2:6])

    rows["R signs at 512"] = (edges(early) == edges(step512)).mean(1)
    rows["persist initial signs"] = (edges(w) == edges(step512)).mean(1)
    rows["R changes at 512"] = (edges(early-w) == edges(step512-w)).mean(1)
    rows["initial descent signs"] = (edges(-gradient) == edges(step512-w)).mean(1)
    rows["R sign lift"] = rows["R signs at 512"] - rows["persist initial signs"]
    rows["R change lift"] = rows["R changes at 512"] - rows["initial descent signs"]
    rows["tie mass"], rows["accuracy"] = ties, acc
    intervals(rows)
    for name, keep in [("all", np.ones_like(hit, bool)), ("q false alarms", (q(w) != 0) & (actual == 0))]:
        print(name, "teacher correct", int(hit[keep].sum()), "/", keep.sum())


def preflight():
    """Check initialization and stock AdamW on the exact batches used by the fused CPU loop."""
    for seed in range(5):
        flat = np.concatenate([p.ravel() for p in checkpoint(seed, 0, (2, 2))])
        np.testing.assert_array_equal(tiny.initial(seed), flat)
    start = tiny.initial(0)
    path = tiny.train(start, 1000000, 128)
    w = torch.nn.Parameter(torch.from_numpy(start))
    opt = torch.optim.AdamW([w], weight_decay=.001)
    err = 0.
    for t, (x, y) in enumerate(torch.from_numpy(np.random.default_rng(1000000).normal(size=(128, 2, 1024)))):
        opt.param_groups[0]["lr"] = .04/np.sqrt(2) * (t/tiny.WARMUP) * .01**(2*t/2**20)
        a, R, O = tiny.unpack(w)
        first = torch.relu(x[:, None]*a)
        second = torch.relu(first @ R.T + y[:, None]*a)
        opt.zero_grad()
        torch.nn.functional.cross_entropy(second @ O.T, (y < x).long()).backward()
        opt.step()
        err = max(err, abs(w.detach().numpy() - path[t+1, 0]).max())
    assert err < 1e-11, err
    print(f"archive 5/5 initializations exact, max error over 128 stock steps {err:.2e}")


def run(seeds):
    print(f"initializations {seeds}, data PCG64 seed+1000000, B=1024, CPU float64, steps={TIMES}")
    starts = np.stack([tiny.initial(s) for s in seeds])
    preds = predictions(starts)

    def replay(item):
        seed, init = item
        path = tiny.train(init, seed + 1000000)[TIMES, 0]
        return path, score(path[-1])

    with ThreadPoolExecutor(2) as pool:
        paths, scores = map(np.stack, zip(*pool.map(replay, zip(seeds, starts))))
    report(preds, paths, scores)


if __name__ == "__main__":
    preflight()
    run(SEEDS)
